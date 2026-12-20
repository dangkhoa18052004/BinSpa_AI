"""No GT/threshold inputs: one fixed source-budget rule on the FULL NMS output."""

def identity(p):return p['source'],p['raw_index']

def source_budget(predictions,nms_indices,number_B0_classes):
    assert number_B0_classes in (1,2)
    assert len({identity(p) for p in predictions})==len(predictions),'duplicate proposal identity'
    assert len(set(nms_indices))==len(nms_indices)
    quota_B0=(500*number_B0_classes+7)//8;quota_main=500-quota_B0
    # Stable sorting preserves the historical NMS order for equal scores.
    ranked=sorted(nms_indices,key=lambda i:-predictions[i]['detector_score'])
    b0=[i for i in ranked if predictions[i]['source']=='B0']
    main=[i for i in ranked if predictions[i]['source']!='B0']
    chosen=set(b0[:quota_B0]+main[:quota_main])
    initial_B0=min(len(b0),quota_B0);initial_main=min(len(main),quota_main)
    for i in ranked:
        if len(chosen)>=500:break
        chosen.add(i) # underused initial budget moves to available proposals of the other source
    selected=[i for i in ranked if i in chosen]
    assert len(selected)==min(500,len(nms_indices)) and len({identity(predictions[i]) for i in selected})==len(selected)
    return selected,dict(quota_B0=quota_B0,quota_main=quota_main,NMS_B0=len(b0),NMS_main=len(main),
        initial_B0=initial_B0,initial_main=initial_main,selected_B0=sum(predictions[i]['source']=='B0' for i in selected),
        selected_main=sum(predictions[i]['source']!='B0' for i in selected),unused_budget_redistributed=len(selected)-initial_B0-initial_main,
        bypasses_shared_cap2000=True)
