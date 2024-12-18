from dataset.segment_patchemb_1215 import build_segment_patchemb


def build_dataset(args, **kwargs):
    if args.dataset == 'segment':
        return build_segment_patchemb(args, **kwargs)
    
    raise ValueError(f'dataset {args.dataset} is not supported')
