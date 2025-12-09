import argparse
import sys
import time
import warnings

sys.path.append('./')  # to run '$ python *.py' files in subdirectories

import torch
import torch.nn as nn
from torch.utils.mobile_optimizer import optimize_for_mobile

import models
from models.experimental import attempt_load, End2End, apply_trt10_nms
from utils.activations import Hardswish, SiLU
from utils.general import set_logging, check_img_size
from utils.torch_utils import select_device
from utils.add_nms import RegisterNMS

# def AddNumNode(onnxName):
#     model=onnx.load(onnxName)

#     score_threshold=onnx.helper.make_tensor('score_threshold',TensorProto.FLOAT,[1],[0.70])
#     iou_threshold=onnx.helper.make_tensor('iou_threshold',TensorProto.FLOAT,[1],[0.6])
#     max_output_boxes_per_class=onnx.helper.make_tensor('max_output_boxes_per_class',TensorProto.INT64,[1],[1])

#     model.graph.initializer.append(score_threshold)
#     model.graph.initializer.append(iou_threshold)
#     model.graph.initializer.append(max_output_boxes_per_class)

#     nms_node=onnx.helper.make_node('NonMaxSuppression',['boxes','scores','max_output_boxes_per_class','iou_threshold','score_threshold'],['num_selected_indices'],center_point_box=1)
#     model.graph.node.append(nms_node)

#     output_nms_value_info=onnx.helper.make_tensor_value_info('num_selected_indices',TensorProto.INT64,shape=['num_selected_indices',3])
#     model.graph.output.append(output_nms_value_info)

#     onnx.save(model,"NewModel.onnx") 


class YOLOv7_TRT10_Wrapper(nn.Module):
    def __init__(self, model, max_det=100, iou_thres=0.45, conf_thres=0.25):
        super().__init__()
        self.model = model
        self.max_det = max_det
        self.iou_thres = iou_thres
        self.conf_thres = conf_thres

    def forward(self, x):
        # 1. YOLOv7 前向推理
        # YOLOv7 的 model(x) 在 export 模式下通常返回 (Batch, N, 85) 的 Tensor
        # 其中 85 = x, y, w, h, obj_conf, class_probs(80)
        out = self.model(x)[0]
        img_h, img_w = x.shape[2], x.shape[3] 
        
        # 2. 拆解输出
        # box: [Batch, N, 4] (cx, cy, w, h)
        box_xywh = out[:, :, 0:4]
        # objectness: [Batch, N, 1]
        obj_conf = out[:, :, 4:5]
        # class scores: [Batch, N, 80]
        cls_probs = out[:, :, 5:]

        # 3. 计算最终分数 (Score = Obj * Class)
        # result: [Batch, N, 80]
        final_scores = obj_conf * cls_probs

        # 4. 坐标转换: xywh (center) -> xyxy (corner)
        # 这是 Standard NMS 必须的
        box_xyxy = torch.zeros_like(box_xywh)
        box_xyxy[:, :, 0] = box_xywh[:, :, 0] - box_xywh[:, :, 2] / 2  # x1
        box_xyxy[:, :, 1] = box_xywh[:, :, 1] - box_xywh[:, :, 3] / 2  # y1
        box_xyxy[:, :, 2] = box_xywh[:, :, 0] + box_xywh[:, :, 2] / 2  # x2
        box_xyxy[:, :, 3] = box_xywh[:, :, 1] + box_xywh[:, :, 3] / 2  # y2

        box_xyxy[:, :, 0].clamp_(0, img_w)
        box_xyxy[:, :, 1].clamp_(0, img_h)
        box_xyxy[:, :, 2].clamp_(0, img_w)
        box_xyxy[:, :, 3].clamp_(0, img_h)

        # 5. 格式调整适配 NMS
        # Standard NMS 要求 scores 格式为 [Batch, Classes, Boxes]
        final_scores_transposed = final_scores.transpose(1, 2)

        # 6. 调用 TRT10 NMS
        # 输出形状 [M, 7]: batch_id, x1, y1, x2, y2, score, class
        nms_out = apply_trt10_nms(
            box_xyxy, 
            final_scores_transposed, 
            self.max_det, 
            self.iou_thres, 
            self.conf_thres
        )
        return nms_out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='/home/jia/models/3classes_ship/weights/best.pt', help='weights path')
    parser.add_argument('--img-size', nargs='+', type=int, default=[736, 1280], help='image size')  # height, width
    parser.add_argument('--batch-size', type=int, default=1, help='batch size')
    parser.add_argument('--dynamic', action='store_true', help='dynamic ONNX axes')
    parser.add_argument('--dynamic-batch', action='store_true', help='dynamic batch onnx for tensorrt and onnx-runtime')
    parser.add_argument('--grid', action='store_true', help='export Detect() layer grid')
    parser.add_argument('--end2end', action='store_true', help='export end2end onnx')
    parser.add_argument('--max-wh', type=int, default=None, help='None for tensorrt nms, int value for onnx-runtime nms')
    parser.add_argument('--topk-all', type=int, default=100, help='topk objects for every images')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='iou threshold for NMS')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='conf threshold for NMS')
    parser.add_argument('--device', default='cpu', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--simplify', action='store_true', help='simplify onnx model')
    parser.add_argument('--include-nms', action='store_true', help='export end2end onnx')
    parser.add_argument('--fp16', action='store_true', help='CoreML FP16 half-precision export')
    parser.add_argument('--int8', action='store_true', help='CoreML INT8 quantization')
    parser.add_argument('--v10', action='store_true', help='whether to export v10')
    opt = parser.parse_args()
    opt.img_size *= 2 if len(opt.img_size) == 1 else 1  # expand
    opt.dynamic = opt.dynamic and not opt.end2end
    opt.dynamic = False if opt.dynamic_batch else opt.dynamic
    print(opt)
    set_logging()
    t = time.time()

    # Load PyTorch model
    device = select_device(opt.device)
    model = attempt_load(opt.weights, map_location=device)  # load FP32 model
    labels = model.names

    # Checks
    gs = int(max(model.stride))  # grid size (max stride)
    opt.img_size = [check_img_size(x, gs) for x in opt.img_size]  # verify img_size are gs-multiples

    # Input
    img = torch.zeros(opt.batch_size, 3, *opt.img_size).to(device)  # image size(1,3,320,192) iDetection

    # Update model
    for k, m in model.named_modules():
        m._non_persistent_buffers_set = set()  # pytorch 1.6.0 compatibility
        if isinstance(m, models.common.Conv):  # assign export-friendly activations
            if isinstance(m.act, nn.Hardswish):
                m.act = Hardswish()
            elif isinstance(m.act, nn.SiLU):
                m.act = SiLU()
        # elif isinstance(m, models.yolo.Detect):
        #     m.forward = m.forward_export  # assign forward (optional)
    model.model[-1].export = not opt.grid  # set Detect() layer grid export
    y = model(img)  # dry run
    if opt.include_nms:
        model.model[-1].include_nms = True
        y = None

    # ONNX export
    try:
        import onnx

        print('\nStarting ONNX export with onnx %s...' % onnx.__version__)
        f = opt.weights.replace('.pt', '.onnx')  # filename
        model.eval()
        output_names = ['classes', 'boxes'] if y is None else ['output']
        dynamic_axes = None
        if opt.dynamic:
            dynamic_axes = {'images': {0: 'batch', 2: 'height', 3: 'width'},  # size(1,3,640,640)
             'output': {0: 'batch', 2: 'y', 3: 'x'}}
        if opt.dynamic_batch:
            opt.batch_size = 'batch'
            dynamic_axes = {
                'images': {
                    0: 'batch',
                }, }
            if opt.end2end and opt.max_wh is None:
                output_axes = {
                    'num_dets': {0: 'batch'},
                    'det_boxes': {0: 'batch'},
                    'det_scores': {0: 'batch'},
                    'det_classes': {0: 'batch'},
                }
            else:
                output_axes = {
                    'output': {0: 'batch'},
                }
            dynamic_axes.update(output_axes)
        if opt.grid:
            if opt.end2end:
                print('\nStarting export end2end onnx model for %s...' % 'TensorRT' if opt.max_wh is None else 'onnxruntime')
                
                # ================== 修改开始 ==================
                if opt.v10:
                    # 1. 针对 v10 的模型封装
                    # 设置 Grid 敏感度等
                    for k, m in model.named_modules():
                        if isinstance(m, torch.nn.Upsample):
                            m.recompute_scale_factor = None
                        elif type(m).__name__ == 'Detect':
                            m.onnx_dynamic = False 
                            m.grid = [torch.zeros(1)] * m.nl 
                            m.inplace = False 
                            m.export = True 
                    
                    # 封装模型
                    model = YOLOv7_TRT10_Wrapper(
                                model, 
                                max_det=100,      
                                iou_thres=0.45,   # 建议用默认值，太高会导致漏检
                                conf_thres=0.25   
                    )
                    
                    # 2. 设置输出名称
                    output_names = ['detections']

                    
                    # 3. 【关键修正】设置 v10 专用的 dynamic_axes
                    # 必须覆盖掉之前可能设置的 'output' 或 'num_dets' 等 key
                    # 这里的 key 'detections' 必须和 output_names 里的字符串完全一致
                    if opt.dynamic_batch:
                        current_dynamic_axes = {
                            'images': {0: 'batch'},
                            'detections': {0: 'num_dets'}  # 输出的第一维是动态的(检测框数量)
                        }
                    else:
                        current_dynamic_axes = {'detections': {0: 'num_dets'}}

                    # 更新 dynamic_axes 变量供 export 使用
                    dynamic_axes = current_dynamic_axes

                # ================== 修改结束 / 原有逻辑分支 ==================
                else:
                    # 这里是旧版 EfficientNMS Plugin 的逻辑
                    model = End2End(model,opt.topk_all,opt.iou_thres,opt.conf_thres,opt.max_wh,device,len(labels))
                    if opt.end2end and opt.max_wh is None:
                        output_names = ['num_dets', 'det_boxes', 'det_scores', 'det_classes']
                        shapes = [opt.batch_size, 1, opt.batch_size, opt.topk_all, 4,
                                  opt.batch_size, opt.topk_all, opt.batch_size, opt.topk_all]
                    else:
                        output_names = ['output']

            else:
                model.model[-1].concat = True

        # 执行导出
        torch.onnx.export(model, img, f, verbose=False, opset_version=13, input_names=['images'],
                          output_names=output_names,
                          dynamic_axes=dynamic_axes)

        # Checks
        onnx_model = onnx.load(f)  # load onnx model
        onnx.checker.check_model(onnx_model)  # check onnx model

        # 【防止报错修正】旧版逻辑会尝试修改 shape，但这不适用于 v10 的单输出
        # 只有在不是 v10 的情况下才去手动修 shape
        if opt.end2end and opt.max_wh is None and not opt.v10:
            for i in onnx_model.graph.output:
                for j in i.type.tensor_type.shape.dim:
                    j.dim_param = str(shapes.pop(0))

        # print(onnx.helper.printable_graph(onnx_model.graph))  # print a human readable model

        # # Metadata
        # d = {'stride': int(max(model.stride))}
        # for k, v in d.items():
        #     meta = onnx_model.metadata_props.add()
        #     meta.key, meta.value = k, str(v)
        # onnx.save(onnx_model, f)

        if opt.simplify:
            try:
                import onnxsim

                print('\nStarting to simplify ONNX...')
                onnx_model, check = onnxsim.simplify(onnx_model)
                assert check, 'assert check failed'
            except Exception as e:
                print(f'Simplifier failure: {e}')

        # print(onnx.helper.printable_graph(onnx_model.graph))  # print a human readable model
        onnx.save(onnx_model,f)
        print('ONNX export success, saved as %s' % f)

        if opt.include_nms:
            print('Registering NMS plugin for ONNX...')
            mo = RegisterNMS(f)
            mo.register_nms()
            mo.save(f)

    except Exception as e:
        print('ONNX export failure: %s' % e)

    # Finish
    print('\nExport complete (%.2fs). Visualize with https://github.com/lutzroeder/netron.' % (time.time() - t))
