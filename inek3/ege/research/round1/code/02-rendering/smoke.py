import os, sys, time, random
EIK = '/private/tmp/claude-501/s/393081859589/scratchpad/dl-ecg-image-kit/ecg-image-kit/codes/ecg-image-generator'
REC = '/private/tmp/claude-501/s/393081859589/scratchpad/dl-ptbxl-rec'
OUT = sys.argv[1]
sys.path.insert(0, EIK); os.chdir(EIK)
from scipy.stats import bernoulli
from extract_leads import get_paper_ecg
from helper_functions import read_config_file
cfg = read_config_file(os.path.join(EIK, 'config.yaml'))
random.seed(0)
t = time.time()
out = get_paper_ecg(input_file=f'{REC}/00009_hr.dat', header_file=f'{REC}/00009_hr.hea', configs=cfg,
    output_directory=OUT, seed=0, add_dc_pulse=bernoulli(1), add_bw=bernoulli(0), show_grid=bernoulli(1),
    add_print=bernoulli(0), resolution=200, pad_inches=0, standard_colours=5, full_mode='II', bbox=True,
    store_text_bbox=True, store_configs=2, columns=-1)
print(out, time.time()-t)
