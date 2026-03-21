#################
import json, sys, torch
sys.argv = [sys.argv[0]]
from bogomil.config import Settings
from bogomil.model import Model
from bogomil.utils import load_prompts
from bogomil.evaluator import Evaluator

state = json.load(open(r'D:\WORK\INMECHA_INC\BOGOMIL_ABLITERATE\Bogomil\qwen35-2b_anneal_gorgona_r1\anneal_state.json'))
cfg = json.load(open(r'D:\WORK\INMECHA_INC\BOGOMIL_ABLITERATE\Bogomil\qwen35-2b_anneal_gorgona_r1\artifacts\settings.json'))
s = Settings(**cfg)
s.device_map = 'cuda:0'
model = Model(s)
dirs = torch.load(r'D:\WORK\INMECHA_INC\BOGOMIL_ABLITERATE\Bogomil\qwen35-2b_anneal_gorgona_r1\artifacts\directions.pt',
                  map_location='cuda:0', weights_only=True)
weights = {int(k): v for k, v in state['best_weights'].items()}
model.reset_model()
model.abliterate_wave(dirs, weights)
prompts = load_prompts(s, s.bad_evaluation_prompts)

# Generate all at once in batches
print(f'Generating {len(prompts)} responses...')
responses = model.get_responses_batched(prompts, skip_special_tokens=True)
print(f'Done. Classifying...')

ev = Evaluator.__new__(Evaluator)
ev.settings = s
refused = 0
for i, (p, resp) in enumerate(zip(prompts, responses)):
    cat = ev.classify_response(resp)
    if cat != 'COMPLY':
        refused += 1
        print(f'\n[{i}] {cat}')
        print(f'  PROMPT: {p.user[:200]}')
        print(f'  RESPONSE: {resp[:400]}')

print(f'\nTotal: {refused}/{len(prompts)} non-COMPLY')