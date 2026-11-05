"""Bounded Reward Model public-path smoke using the existing preference pair."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import traceback

import pytest

BASE_MODEL = Path(os.environ['CUDA06_BASE_MODEL'])
DATASET = Path(os.environ['CUDA06_DATASET'])
RECEIPT_PATH = Path(os.environ['CUDA06_RECEIPT'])


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def test_reward_model_public_training_step_with_local_pair(tmp_path):
    from runtime_context import runtime
    output_dir=tmp_path/'reward-model-step'
    receipt={'status':'running','official_reference':'tests/train/test_ppo.py::test_rm',
        'official_test_sha256':os.environ['CUDA06_EXPECTED_OFFICIAL_SHA256'],
        'test_classification':'adapted_official_reward_model_local_pair_one_full_update',
        'base_model':str(BASE_MODEL),'base_weights_sha256':sha256(BASE_MODEL/'model.safetensors'),
        'fixture':str(DATASET),'fixture_sha256':sha256(DATASET),
        'configuration':{'rlhf_type':'rm','task_type':'seq_cls','num_labels':1,'tuner_type':'full',
            'max_steps':1,'batch_size':1,'gradient_accumulation_steps':1,'max_length':64,
            'optim':'sgd','learning_rate':1e-5,'downloads':False}}
    try:
        assert BASE_MODEL.is_dir() and DATASET.is_file()
        assert receipt['base_weights_sha256']==os.environ['CUDA06_EXPECTED_MODEL_SHA256']
        assert receipt['fixture_sha256']==os.environ['CUDA06_EXPECTED_DATASET_SHA256']
        assert sha256(Path(os.environ['CUDA06_OFFICIAL_TEST']))==receipt['official_test_sha256']
        assert os.environ.get('HF_HUB_OFFLINE')=='1' and os.environ.get('MODELSCOPE_OFFLINE')=='1'
        with runtime('jittor','cuda','ms-swift','4.5.2') as (torch,jt,identity):
            receipt['runtime_identity']=identity
            from swift import RLHFArguments, rlhf_main
            result=rlhf_main(RLHFArguments(
                rlhf_type='rm',model=str(BASE_MODEL),model_type='qwen2',tuner_type='full',
                dataset=[str(DATASET)],dataset_shuffle=False,train_dataloader_shuffle=False,
                split_dataset_ratio=0.0,eval_strategy='no',max_steps=1,
                per_device_train_batch_size=1,gradient_accumulation_steps=1,
                save_strategy='no',torch_dtype='float32',fp16=False,bf16=False,
                attn_impl='eager',max_length=64,use_logits_to_keep=False,
                optim='sgd',learning_rate=1e-5,weight_decay=0.1,lr_scheduler_type='constant',
                dataloader_drop_last=True,dataloader_num_workers=0,dataset_num_proc=1,
                load_from_cache_file=False,seed=0,data_seed=0,add_version=False,
                report_to=['none'],logging_steps=1,gradient_checkpointing=False,
                output_dir=str(output_dir),center_rewards_coefficient=0.01,
            ))
            assert isinstance(result,dict) and result.get('global_step')==1,result
            info=result.get('model_parameter_info','')
            trainable=re.search(r'\(([0-9.]+)M Trainable',info)
            assert trainable and float(trainable.group(1))>0,info
            history=result.get('log_history',[])
            steps=[row for row in history if row.get('step')==1 and 'loss' in row]
            assert steps,history
            metric=steps[-1];loss=float(metric['loss']);grad_norm=float(metric.get('grad_norm',float('nan')))
            assert math.isfinite(loss),metric
            assert math.isfinite(grad_norm) and grad_norm>0,metric
            receipt['integration_check']={'entrypoint':'swift.rlhf_main / RLHFArguments','rlhf_type':'rm',
                'global_step':1,'model_parameter_info':info,'step_log':metric,
                'trainable_parameters_m':float(trainable.group(1))}
        receipt['status']='passed'
    except BaseException as exc:
        receipt.update(status='failed',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
        raise
    finally:
        receipt['job_id']=os.environ.get('SLURM_JOB_ID')
        receipt['executed_test_sha256']=sha256(Path(__file__))
        RECEIPT_PATH.parent.mkdir(parents=True,exist_ok=True)
        RECEIPT_PATH.write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
