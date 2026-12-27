def single_video_inputs(inputs):
    """Preserve the exact sample rate while adapting a one-video request."""
    kwargs = inputs['mm_processor_kwargs']
    fps = kwargs['fps']
    if len(inputs['videos']) != 1 or not isinstance(fps, list) or len(fps) != 1:
        raise ValueError('Expected one video with one sample rate')
    if not isinstance(fps[0], float) or fps[0] <= 0:
        raise ValueError('Invalid video sample rate')
    frames = len(inputs['videos'][0])
    if frames != 18 or 'video_metadata' in kwargs:
        raise ValueError('Expected the single predecoded video without existing metadata')
    metadata = dict(total_num_frames=frames, fps=fps[0], frames_indices=list(range(frames)))
    return dict(inputs, mm_processor_kwargs=dict(kwargs, fps=fps[0], video_metadata=[metadata]))
