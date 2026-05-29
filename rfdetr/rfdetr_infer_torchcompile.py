import gc
import torch
import weakref

def cleanup_gpu_memory(obj=None, verbose: bool = False):

    if not torch.cuda.is_available():
        if verbose:
            print("[INFO] CUDA is not available. No GPU cleanup needed.")
        return

    def get_memory_stats():
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        return allocated, reserved

    torch.cuda.synchronize()

    if verbose:
        alloc, reserv = get_memory_stats()
        print(f"[Before] Allocated: {alloc / 1024**2:.2f} MB | Reserved: {reserv / 1024**2:.2f} MB")

    # Ensure we drop all strong references
    if obj is not None:
        ref = weakref.ref(obj)
        del obj
        if ref() is not None and verbose:
            print("[WARNING] Object not fully garbage collected yet.")

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

    torch.cuda.synchronize()

    if verbose:
        alloc, reserv = get_memory_stats()
        print(f"[After]  Allocated: {alloc / 1024**2:.2f} MB | Reserved: {reserv / 1024**2:.2f} MB")


def main(batch_size,model_size,resolution,dtype):


    import supervision as sv

    # ds = sv.DetectionDataset.from_coco(
    #     images_directory_path=f"val2017",
    #     annotations_path=f"coco_annotations_2017/annotations/instances_val2017.json",
    # )
    from rfdetr import RFDETRMedium,RFDETRLarge,RFDETRNano,RFDETRSmall,RFDETRBase
    model = None
    if model_size == "medium" :
        model = RFDETRMedium()
    elif model_size == "small":
        model = RFDETRSmall()
    elif model_size == "large":
        model = RFDETRLarge()
    elif model_size == "nano": 
        model = RFDETRNano()
    elif model_size == "base":
        model = RFDETRBase()
    model.optimize_for_inference()

    # model = model.model.model

    import supervision as sv
    from tqdm import tqdm
    from supervision.metrics import MeanAveragePrecision
    from torchvision.datasets import CocoDetection as CocoDataset

    # import torchvision.datasets.CocoDetection as CocoDataset

    from torchvision.transforms import PILToTensor
    import torchvision.transforms as T
    import datasets
    from datasets.coco import build

    # ds = CocoDetection(
    #         img_folder = f"val2017",
    #         ann_file = f"coco_annotations_2017/annotations/instances_val2017.json",
    # )
    import argparse
    from config import RFDETRMediumConfig , RFDETRLargeConfig ,RFDETRNanoConfig,RFDETRSmallConfig,RFDETRBaseConfig
    cfg =None
    if model_size == "medium" :
        cfg = RFDETRMediumConfig()
    elif model_size == "small":
        cfg = RFDETRSmallConfig()
    elif model_size == "large":
        cfg = RFDETRLargeConfig()
    elif model_size == "nano": 
        cfg = RFDETRNanoConfig()
    elif model_size == "base":
        cfg = RFDETRBaseConfig()
    
    # cfg = RFDETRMediumConfig() 

    args = argparse.Namespace(
            square_resize_div_64=True,
            coco_path='.' ,
            multi_scale=True,
            expanded_scales=True,
            do_random_resize_via_padding=True,
            num_windows=cfg.num_windows,
            patch_size=cfg.patch_size
        )
    ds = build('val',args,resolution=resolution)
    # print(len(ds[0]))
    # print(ds[0][1])
    # print(ds[1][1])
    # print(type(ds[0][1]))
    # exit()
    import util.misc as utils
    data_loader = torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=utils.collate_fn,
    )
    # val_iter = iter(data_loader)
    # img,targets = next(val_iter)

    targets = []
    predictions = []
    from PIL import Image
    # print('-------------------------------')
    # print()
    i=0

        # custom code start
    def pre_forward_hook(name) :
        def prehook_closure(module,input) :
            torch.cuda.nvtx.range_push(f"{name}")
        return prehook_closure
    def forward_hook(name) :
        def forward_hook_closure(module,input,output) :
            torch.cuda.nvtx.range_pop()
        return forward_hook_closure

    # for idx,m in enumerate(model.model.model.named_modules()) :
    #     import re
    #     m[1].module_name = m[0]
    #     # if ("attn" in m[0] or "attention" in m[0]) and not "Deform" in m[1].__class__.__name__ :
    #     m[1].register_forward_pre_hook(pre_forward_hook(m[0]))
    #     m[1].register_forward_hook(forward_hook(m[0]))
        # print(m[0], type(m[1]), m[1].__class__.__name__)
    # exit()
    # torch._dynamo.config.capture_scalar_outputs = True
    model.model.model = model.model.model.to(dtype)
    model.model.model = torch.compile(
                    model.model.model,
                    # dynamic=False,
                # mode="default")
                mode="max-autotune"
                        )
    # print(next(model.model.model.parameters()).dtype)
    _device =next(model.model.model.parameters()).device
    # exit()
    # print(torch.backends.cuda.math_sdp_enabled())
    # exit()
    nsight_step =0
    nsight_warmup= 10
    nsight_limit=25
    for  image, target in tqdm(data_loader):

            
        image = image.to('cuda')
        image = image.to(dtype)
        if nsight_step == nsight_warmup : torch.cuda.cudart().cudaProfilerStart()

        if nsight_step >= nsight_warmup : torch.cuda.nvtx.range_push("iterations{}".format(nsight_step))
        # from torch import _dynamo as dynamo
        # torch._dynamo.config.capture_scalar_outputs = True
        # _trace = dynamo.explain(model.model.model)(image) 
        # with open("dynamo_new_Graph_v1_fp16_rfdetr.txt", "w", encoding="utf-8") as f:
        #     f.write(str(_trace))
        # exit()
        # start = torch.cuda.Event(enable_timing=True)
        # end = torch.cuda.Event(enable_timing=True)
        with torch.no_grad():

            detections = model.model.model(image)

        if nsight_step >= nsight_warmup : torch.cuda.nvtx.range_pop()
        # print(start.elapsed_time(end), "ms")

        nsight_step +=1

        if nsight_step >= nsight_limit :
            break
        # targets.append(target)
        # predictions.append(detections)
if __name__ == '__main__':

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument('--batch' , type=int)
    
    # parser.add_argument('--block-size' , type=int)
    # parser.add_argument('--num-warps',type=int)
    
    parser.add_argument('--model-size' , type=str)
    parser.add_argument('--resolution' , type=int)
    parser.add_argument('--dtype' , type=str)


    args = parser.parse_args()
    if args.dtype =="fp16" :
        dtype= torch.float16
    elif args.dtype =="fp32":
        dtype= torch.float32
    main(args.batch,args.model_size,args.resolution,dtype)
