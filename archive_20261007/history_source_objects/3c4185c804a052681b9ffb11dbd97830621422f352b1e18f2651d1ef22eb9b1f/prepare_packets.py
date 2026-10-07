"""Extract only new physical-FIT supervision from the reviewed parent packets.

No query truth is opened and no inherited model/optimizer/RNG is loaded into a
model. Parent bytes and official provenance hashes remain explicit evidence.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import shutil
import torch
from source.packet_contract import (require,sha,validate_packet,hash_text_ids,tensor_sha,atomic_torch_save,write_new,PROTOCOL,METHODS)
from research_worker import SOURCE_FILES

PARENT_KEYS={'schema','scope','fit_x22','fit_y_z','fit_y_physical','query_x22','fit_ids','query_ids',
             'target_mean','target_std','fit_units','feature_names','target_names','transforms','provenance','query_truth_physically_absent'}

def extract(parent,path,parent_descriptor):
    require(sha(path)==parent_descriptor['sha256'],'Reviewed immutable parent packet')
    require(set(parent)==PARENT_KEYS and parent['schema']=='conditional_energy_FIT_only_packet_v2'
            and parent['query_truth_physically_absent'] is True,'Exact physical parent packet schema')
    packet={k:copy.deepcopy(parent[k]) for k in ('scope','fit_x22','fit_y_physical','query_x22','fit_ids','query_ids',
                                               'feature_names','target_names','transforms','query_truth_physically_absent')}
    packet['schema']='model_dream_fit_packet_v1'
    prov=parent['provenance']
    packet['provenance']={'parent_packet_sha256':sha(path),
        'official_provenance_review_sha256':prov['official_provenance_review_sha256'],
        'FIT_ids_sha256':prov['source_FIT_ids_sha256'],'FIT_x21_fp32_sha256':prov['source_FIT_feature_array_sha256'],
        'FIT_y_physical_sha256':tensor_sha(parent['fit_y_physical']),'legacy_state_discarded':True}
    require(len(packet['fit_ids'])==parent_descriptor['FIT_rows'] and len(packet['query_ids'])==parent_descriptor['query_rows'],'Exact parent role counts')
    validate_packet(packet)
    return packet

def main():
    p=argparse.ArgumentParser();p.add_argument('--parent-freeze',required=True);p.add_argument('--parent-freeze-sha',required=True)
    p.add_argument('--output',required=True);a=p.parse_args()
    parent=Path(a.parent_freeze).resolve();out=Path(a.output).resolve();here=Path(__file__).resolve().parent
    require(sha(parent)==a.parent_freeze_sha and not out.exists(),'One new prepared capsule set')
    f=json.loads(parent.read_text(encoding='utf-8-sig'))
    require(f['schema']=='conditional_energy_v2_freeze','Reviewed parent freeze')
    records=[]
    for ordinal,d in enumerate(f['packets']):
        require(d['scope']==f'repeat_f{ordinal}_inner','Only three registered own-inner scopes')
        path=parent.parent/'input_packets'/d['file']
        require(sha(path)==d['sha256'],'Parent bytes before deserialization')
        source=torch.load(path,map_location='cpu',weights_only=False)
        packet=extract(source,path,d)
        capsule=out/d['scope'];capsule.mkdir(parents=True,exist_ok=False)
        for name in SOURCE_FILES:
            destination=capsule/name;destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(here/name,destination)
        digest=atomic_torch_save(capsule/'input_packet.pt',packet)
        manifest={'schema':'model_dream_private_capsule_v1','scope':d['scope'],
            'packet':{'file':'input_packet.pt','sha256':digest,'FIT_rows':len(packet['fit_ids']),
                      'query_rows':len(packet['query_ids']),'FIT_ids_sha256':hash_text_ids(packet['fit_ids']),
                      'query_truth_physically_absent':True},
            'source_hashes':{name:sha(here/name) for name in SOURCE_FILES},
            'provenance':{'parent_freeze_sha256':a.parent_freeze_sha,'parent_packet_sha256':d['sha256'],
                          'official_provenance_review_sha256':packet['provenance']['official_provenance_review_sha256']},
            'plan':{'protocol':PROTOCOL,'methods':list(METHODS),'seed':263103+ordinal,'threads':2,'device':'cuda:0'}}
        mdigest=write_new(capsule/'CAPSULE.json',manifest)
        records.append({'scope':d['scope'],'capsule':str(capsule),'manifest_sha256':mdigest,
                        'packet_sha256':digest,'parent_packet_sha256':d['sha256'],'FIT_rows':len(packet['fit_ids']),
                        'query_rows':len(packet['query_ids']),'query_truth_physically_absent':True})
    write_new(out/'PREPARED.json',{'schema':'model_dream_prepared_capsules_v1','parent_freeze_sha256':a.parent_freeze_sha,
                                 'capsules':records,'training_updates':0,'query_truth_read':False})

if __name__=='__main__':main()
