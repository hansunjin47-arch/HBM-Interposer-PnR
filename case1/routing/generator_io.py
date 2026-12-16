import os
import pandas as pd

GROUP_MAP = {'G1': 'group1', 'G2': 'group2', 'G3': 'group3', 'G4': 'group4', 'G5': 'group5'}

def write_generator_instance_csv(instance_dir, out_dir):
    micro = pd.read_csv(os.path.join(instance_dir, 'micro_bump.csv'))
    c4 = pd.read_csv(os.path.join(instance_dir, 'C4_candidate.csv'))

    micro['group'] = micro['group'].map(GROUP_MAP).fillna(micro['group'])
    micro['netname'] = micro['group'].astype(str) + '_' + micro['micro_id'].astype(str)
    origin_data = micro.rename(columns={'micro_x': 'tsv_x', 'micro_y': 'tsv_y'})[['netname', 'group', 'tsv_x', 'tsv_y']]

    pkg_candidate_data = c4.rename(columns={'C4_x': 'bump_x', 'C4_y': 'bump_y'})
    pkg_candidate_data['netname'] = pkg_candidate_data['candidate_id'].astype(str)
    pkg_candidate_data = pkg_candidate_data[['netname', 'bump_x', 'bump_y']]

    os.makedirs(out_dir, exist_ok=True)
    origin_file = os.path.join(out_dir, 'base_die_bump_generator.csv')
    pkg_file = os.path.join(out_dir, 'pkg_bump_generator.csv')
    origin_data.to_csv(origin_file, index=False)
    pkg_candidate_data.to_csv(pkg_file, index=False)

    return origin_file, pkg_file
