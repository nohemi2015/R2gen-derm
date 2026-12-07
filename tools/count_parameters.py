"""Count instantiated and active parameters outside the image encoder (Supplementary Material S6).
The code instantiates the relational memory in every variant; the BASE variants do not use it.
Usage (from the repository root): python tools/count_parameters.py"""
import json, os, sys, types
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from modules.encoder_decoder import EncoderDecoder
for run in ['vitl_rm_mcln_s0', 'vitl_base_s0', 'vitl_basewide_s0', 'vitl_rm_s0']:
    d = f'{ROOT}/paper_results/ham10000_desc2/{run}'
    a = json.load(open(f'{d}/args.json')); v = json.load(open(f'{d}/vocab.json'))
    tok = types.SimpleNamespace(idx2token={int(k): t for k, t in v['idx2token'].items()})
    tok.get_vocab_size = lambda tok=tok: len(tok.idx2token)
    m = EncoderDecoder(types.SimpleNamespace(**a), tok)
    total = sum(p.numel() for p in m.parameters()); rm = sum(p.numel() for p in m.model.rm.parameters())
    active = total - rm if a['variant'] == 'base' else total
    print(f"{run:20s} variant={a['variant']:8s} d_ff={a['d_ff']:5d} instantiated={total:,} memory={rm:,} active={active:,}")
