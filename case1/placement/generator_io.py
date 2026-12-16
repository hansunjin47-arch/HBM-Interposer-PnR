import os
import pandas as pd

GROUP_MAP = {'G1': 'group1', 'G2': 'group2', 'G3': 'group3', 'G4': 'group4', 'G5': 'group5'}

def load_generator_instance(instance_dir):
    micro = pd.read_csv(os.path.join(instance_dir, 'micro_bump.csv'), dtype={'micro_id': str})
    c4 = pd.read_csv(os.path.join(instance_dir, 'C4_candidate.csv'))

    micro['group'] = micro['group'].map(GROUP_MAP).fillna(micro['group'])
    micro['netname'] = micro['group'].astype(str) + '_' + micro['micro_id'].astype(str)
    result_data = micro.rename(columns={'micro_x': 'tsv_x', 'micro_y': 'tsv_y'})[['netname', 'group', 'tsv_x', 'tsv_y']]

    pkg_candidate_data = c4.rename(columns={'C4_x': 'bump_x', 'C4_y': 'bump_y'})
    pkg_candidate_data['netname'] = pkg_candidate_data['candidate_id'].astype(str)
    pkg_candidate_data = pkg_candidate_data[['netname', 'bump_x', 'bump_y']]

    return result_data, pkg_candidate_data
