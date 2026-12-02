"""Score MCA letters and NA numbers using explicitly configured MRA thresholds."""
import argparse
import math
from .common import read_json,write_json


def score_predictions(questions,predictions,thresholds):
    if not thresholds or any(not math.isfinite(t) or not 0<t<1 for t in thresholds):
        raise ValueError('MRA thresholds must be a nonempty list in (0,1)')
    if len(set(thresholds))!=len(thresholds):raise ValueError('Duplicate MRA thresholds')
    mca=[];na=[];by_task={};ids=set()
    for q in questions:
        if q['question_id'] in ids:raise ValueError('Duplicate question_id')
        ids.add(q['question_id']);value=predictions.get(q['question_id'])
        if q['answer_type']=='MCA':
            score=float(isinstance(value,str) and value.strip().upper()==q['answer_letter']);mca.append(score)
        elif q['answer_type']=='NA':
            truth=float(q['ground_truth'])
            if not math.isfinite(truth) or truth<=0:raise ValueError('NA ground truth must be positive')
            try:
                number=float(value) if not isinstance(value,bool) else float('nan')
                error=abs(number-truth)/truth
            except (TypeError,ValueError):error=float('inf')
            score=sum(error<=t for t in thresholds)/len(thresholds);na.append(score)
        else:raise ValueError('Unknown answer_type')
        by_task.setdefault(q['task_type'],[]).append(score)
    mean=lambda values:sum(values)/len(values) if values else None
    return dict(mca_accuracy=mean(mca),na_mra=mean(na),mca_count=len(mca),na_count=len(na),
                thresholds=thresholds,per_task={k:dict(count=len(v),score=mean(v)) for k,v in by_task.items()},
                missing_predictions=sum(q['question_id'] not in predictions for q in questions))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--qa',required=True);p.add_argument('--predictions',required=True)
    p.add_argument('--thresholds',required=True,help='Comma-separated relative error thresholds; no implicit benchmark default')
    p.add_argument('--output',required=True);a=p.parse_args()
    result=score_predictions(read_json(a.qa),read_json(a.predictions),[float(v) for v in a.thresholds.split(',')]);write_json(a.output,result)
    print(result)


if __name__=='__main__':main()
