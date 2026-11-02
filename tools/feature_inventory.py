"""Discover Swift registry axes and official workflows; never assign support."""
import re
GROUP_TITLES={
 'cli':{'zh':'官方 CLI 与工作流入口','en':'Official CLI and workflow entry points'},
 'task':{'zh':'训练任务类型','en':'Training task types'},
 'trainer':{'zh':'标准 Trainer','en':'Standard trainers'},
 'rlhf':{'zh':'RLHF 方法','en':'RLHF methods'},
 'tuner':{'zh':'Swift 自带 tuner 注册','en':'Swift-native tuner registrations'},
 'megatron_cli':{'zh':'Megatron CLI','en':'Megatron CLI'},
 'megatron_trainer':{'zh':'Megatron Trainer','en':'Megatron trainers'},
 'optional-guides':{'zh':'官方可选功能与教程','en':'Official optional features and guides'},
 'model_family':{'zh':'注册模型家族','en':'Registered model families'},
}
def slug(value):return re.sub('[^a-z0-9]+','-',value.lower()).strip('-')
def discover(catalog,paths):
 paths=set(paths);rows=[]
 for axis in catalog['axes']:
  group=axis['axis']
  if group not in GROUP_TITLES:raise ValueError('Unknown registry axis needs classification: '+group)
  for member in axis['members']:
   name=member['name'];sources=sorted(set(member['sources']))
   if not sources or not set(sources)<=paths:raise ValueError('Registry source missing')
   rows.append(dict(id='registry-'+group+'-'+name,group=group,category='registry_declaration',
                    description_zh=name+'：'+GROUP_TITLES[group]['zh'],description_en=name+': '+GROUP_TITLES[group]['en'],
                    sources=sources,discovery_ids=[group+':'+name]))
 titles={'Pre-training-and-Fine-tuning':('预训练与监督微调','Pretraining and supervised fine-tuning'),
         'Inference-and-deployment':('推理与部署','Inference and deployment'),'Use-tuners':('参数高效微调','Parameter-efficient tuning'),
         'Export-and-push':('合并、量化、导出与发布','Merging, quantization, export and publishing'),
         'Evaluation':('模型评估','Model evaluation'),'Ray':('Ray 分布式训练','Ray distributed training'),
         'Agent-support':('Agent 多轮与工具交互','Agent multi-turn/tool interaction'),'Distillation':('知识蒸馏','Distillation'),
         'Sample':('样本采集','Sample generation'),'RLHF':('强化学习与偏好优化','Reinforcement learning and preference optimization'),
         'GRPO':('GRPO 训练','GRPO training'),'GRPO-Multi-Modal-Training':('多模态 GRPO','Multimodal GRPO'),
         'GRPO-Code-Training':('代码任务 GRPO','Code-task GRPO'),'Embedding':('Embedding 模型训练','Embedding model training'),
         'Reranker':('Reranker 模型训练','Reranker model training'),'NPU-support':('Ascend 使用','Ascend usage'),
         'AMD-support':('AMD/ROCm 使用','AMD/ROCm usage'),'Elastic':('弹性训练','Elastic training'),
         'Multimodal-Model':('Megatron 多模态模型','Megatron multimodal models'),'LoRA-Training':('Megatron LoRA','Megatron LoRA'),
         'Custom-dataset':('自定义数据集','Custom datasets'),'Custom-model':('自定义模型','Custom models')}
 for path in sorted(paths):
  if not path.startswith(('docs/source/Instruction/','docs/source/BestPractices/','docs/source/Customization/','docs/source/Megatron-SWIFT/')) or not path.endswith('.md') or 'Metax' in path:continue
  stem=path.rsplit('/',1)[-1][:-3];zh,en=titles.get(stem,(stem.replace('-',' '),stem.replace('-',' ')))
  sources=[path];english=path.replace('docs/source/','docs/source_en/',1)
  if english in paths:sources.append(english)
  rows.append(dict(id='guide-'+slug(path),group='optional-guides',category='optional_guidance',description_zh=zh+'（官方指南/扩展入口）',description_en=en+' (official guide/extension entry point)',sources=sources,discovery_ids=[path]))
 if len({row['id'] for row in rows})!=len(rows):raise ValueError('Duplicate feature ids')
 return sorted(rows,key=lambda row:(row['group'],row['id']))
