vqencode import build_segment_vqencode


def build_dataset(args, **kwargs):
    if args.dataset == 'segment':
        return build_segment_vqencode(args, **kwargs)
    
    raise ValueError(f'dataset {args.dataset} is not supported')
