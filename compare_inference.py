"""So sánh tín hiệu hộp trên cùng mốc đo. Không dùng số hộp làm nhãn thật."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from pipeline import Durian360Pipeline
from video_sampler import _sample_video_360
from inference_options import predict_regions
from rotation_tracker import filter_boxes


def compare(pipe,path):
    views,_ = _sample_video_360(path,pipe.cfg["sampling"]["num_views"],1)
    boxes = pipe.size_adapter.predict_views(views, batch_size=4)
    pipe.size_adapter.aggregate(views,boxes)
    rois = {v.source_frame_idx:v.fruit_roi for v in views}
    for size in (640,800,960,1280):
        for crop in (False,True):
            row = dict(file=path.name,frames=len(views),imgsz=size,crop=crop,
                       detected_roi=sum(r is not None and r.source=="detected" for r in rois.values()))
            for name,model in [('locule',pipe.locule_adapter),('defect',pipe.defect_adapter)]:
                model.imgsz=size
                model.conf=.20
                start=perf_counter()
                out=predict_regions(model,views,rois,4,crop)
                elapsed=perf_counter()-start
                selected=[filter_boxes(rois[v.source_frame_idx],b) for v,b in zip(views,out)]
                row[name+'_ms']=round(elapsed*1000,1)
                row[name]={label:{str(c):sum(b.label==label and b.conf>=c for boxes in selected for b in boxes)
                                  for c in (.2,.25,.35,.4,.5,.6,.75)} for label in model.expected_labels}
                row[name+'_frames']=sum(any(b.conf>=.25 for b in boxes) for boxes in selected)
            yield row


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('videos',type=Path,nargs='+')
    args=parser.parse_args()
    model=Durian360Pipeline()
    for clip in args.videos:
        for result in compare(model,clip):
            print(json.dumps(result,ensure_ascii=False),flush=True)
