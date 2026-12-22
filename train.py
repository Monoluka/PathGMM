import argparse, hashlib, json, sys
from pathlib import Path
from time import perf_counter
from threadpoolctl import threadpool_limits
import numpy as np
import torch
from settings import Settings
from pairs import prepare_epoch
from consensus import view_neighbors
from objective import Latent, contrast_loss
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'gmm'))
from experiments import run_path_generated_contrast as old
e, ref = old.e, old.e.ref
ref.HCL_ROOT = ROOT
PRETRAIN = ROOT/'checkpoints/UCI6.h5'
def save_state(file, value):
    temp = file.with_suffix('.tmp')
    torch.save(value, temp)
    temp.replace(file)


def models(views,device):
    model = ref.MultiViewVaDE([v.shape[1] for v in views],10,[500,500,2000],10,
                              ref.data_spec('uci6')['activation']).to(device)
    return model, ref.TrainablePathPrior(10,10).to(device)


def fresh_initial(seed,views,device):
    file = OUT/f'initial_seed{seed}.pt'
    if file.exists():
        return file
    ref.seed_all(seed)
    model, prior = models(views,device)
    ref.load_dmvcvae_pretrained(PRETRAIN,model)
    with torch.no_grad():
        mu, lv = ref.encode_all(model,views)
        generator = torch.Generator(device=device).manual_seed(seed+40001)
        init_z = mu + torch.randn(mu.shape,device=device,generator=generator)*(.5*lv).exp()
        generator = torch.Generator(device=device).manual_seed(seed+60001)
        epsilon = torch.randn(mu.shape,device=device,generator=generator)
    with threadpool_limits(limits=2):
        info = ref.initialize_priors(model,prior,init_z.cpu().numpy(),seed)
    save_state(file,dict(model=model.state_dict(),prior=prior.state_dict(),epsilon=epsilon.cpu()))
    e.save(file.with_suffix('.json'),dict(seed=seed,initialization=info,sha256=e.base.fingerprint(file),labels_loaded=False))
    return file


@torch.no_grad()
def evaluate_state(epoch, model, prior, views, epsilon, priority, path):
    lp, agreement, mu, lv, _ = old.d.full.ORIGINAL_POSTERIOR(model,prior,views)
    graph = e.geometry(model,views)
    pos = e.positive_pairs(graph,old.d.GEOMETRY,mu.device)
    near = torch.as_tensor(graph['near'],device=mu.device)
    neg = e.negative_pairs(lp,agreement,near,priority,.9)
    trace = old.d.trace_input(lp,agreement,pos,neg)
    old.original.ACTIVE = epoch >= 200
    probability, stats = old.original.solve_epoch(trace,epoch+1)
    assert stats['converged'],(epoch,stats)
    e.save(path.with_suffix('.json'),dict(next_step=epoch+1,positive_edges=len(trace['pos_src']),
           negative_edges=len(trace['neg_src']),raw_gate=int(stats.get('gated_rows',0)),
           neighbor_corrections=int(stats.get('selected_rows',0))))
    target = torch.as_tensor(probability,device=mu.device,dtype=lp.dtype)
    fixed_z = mu+epsilon*(.5*lv).exp()
    max_logp, hard = lp.max(1)
    np.savez_compressed(path, native=prior.log_joint(fixed_z).argmax(1).cpu().numpy().astype(np.uint8),
                        P=hard.cpu().numpy().astype(np.uint8),R=probability.argmax(1).astype(np.uint8),
                        Pmax=max_logp.exp().cpu().numpy(),mixture_weights=prior.log_path_probabilities.exp().cpu().numpy())
    return target, (lp,mu), (fixed_z,lv)


def train_arm(seed,arm,initial,views,device,cfg):
    directory = OUT/arm
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'done.json').exists():
        return
    progress = directory/'latest.pt'
    initial_hash = e.base.fingerprint(initial)
    ref.seed_all(seed+100000)
    model,prior = models(views,device)
    opt = old.optimizer_for(model,prior)
    network = old.network_parameters(model)
    rng = torch.Generator(device=device).manual_seed(seed+81300)
    state = torch.load(progress if progress.exists() else initial,map_location='cpu',weights_only=False)
    model.load_state_dict(state['model'])
    prior.load_state_dict(state['prior'])
    epsilon = state['epsilon'].to(device)
    start = state.get('epoch',0)

    neg_rng = torch.Generator(device=device).manual_seed(seed+917300)
    view_ids = view_neighbors(views,cfg.topk) if arm=='full' and cfg.weight else None
    if start:
        assert state['initial_sha256']==initial_hash
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'],device)
        rng.set_state(state['contrast_rng'])
        neg_rng.set_state(state['negative_rng'])
    del state
    priority = e.negative_priority(len(views[0]),seed,device)
    start_time = perf_counter()
    target, posterior, fixed = evaluate_state(start,model,prior,views,epsilon,priority,directory/f'p{start:03}.npz')
    if start == 0:
        with torch.no_grad():
            z, lv = fixed
            rec = sum((decoder(z)-x).square().sum(1).mean() for decoder,x in zip(model.decoders,views))
            reg = prior.vae_regularizer(posterior[1],lv,target)
        e.save(directory/'m000.json',dict(epoch=0,rec=float(rec),vade=float(reg),fit=None,aux=0.,active=0,
                                        selected_positive_cosine=None,selected_negative_cosine=None,selected_cosine_gap=None))
    del fixed
    for epoch in range(start+1,LAST+1):
        selected_count = 0

        weight, progress_ratio = cfg.schedule(epoch)
        bank = prepare_epoch(cfg,progress_ratio,model,prior,views,view_ids) if weight else None
        model.train()
        order = torch.randperm(len(target),device=device)
        noise = hashlib.sha256()
        sums = []
        for ids in order.split(200):
            opt.zero_grad(set_to_none=True)
            base,_,_,rec,reg,ctx = old.d.full.match.BASE_LOSS(model,prior,[v[ids] for v in views],target[ids],'em_only')
            fit, _ = old.posterior_kl(prior,ctx['mu'],ctx['lv'],target[ids])
            normal = base + .5*fit if epoch>100 else base

            aux = base.new_zeros(())
            if bank is not None:
                latent = Latent(ctx['mu'],ctx['lv'],None)  # mu anchor only
                aux, stats, _, _ = contrast_loss(cfg,prior,latent,bank,ids,rng,neg_rng)
                selected_count += int(stats[0])
            total = normal + weight*aux
            assert torch.isfinite(total)
            total.backward()
            torch.nn.utils.clip_grad_norm_(network,100.,error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(prior.parameters(),100.,error_if_nonfinite=True)
            opt.step()
            noise.update(ctx['noise'].detach().cpu().numpy().tobytes())
            sums.append(torch.stack([rec.detach(),reg.detach(),fit.detach(),aux.detach(),total.detach()]))
        hashes = dict(order=e.base.tensor_sha(order),noise=noise.hexdigest())
        if epoch<=100 and epoch%10==0:
            for group in opt.param_groups:
                group['lr'] *= .9
        rec,reg,fit,aux,total = torch.stack(sums).mean(0).cpu().tolist()
        e.save(directory/f'm{epoch:03}.json',dict(epoch=epoch,rec=rec,vade=reg,fit=fit,aux=aux,total=total,active=selected_count,
                   weight=weight,**hashes))
        target,posterior,_ = evaluate_state(epoch,model,prior,views,epsilon,priority,directory/f'p{epoch:03}.npz')
        if epoch in READOUTS or epoch%20==0:
            state = dict(model=model.state_dict(),prior=prior.state_dict(),epsilon=epsilon.cpu(),optimizer=opt.state_dict(),
                         cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device),contrast_rng=rng.get_state(),negative_rng=neg_rng.get_state(),
                         epoch=epoch,initial_sha256=initial_hash)
            save_state(progress,state)
        if epoch in READOUTS or epoch%25==0:
            print(f'seed={seed} arm={arm} M={epoch} selected={selected_count} seconds={perf_counter()-start_time:.1f}',flush=True)
    e.save(directory/'done.json',dict(seed=seed,arm=arm,epoch=LAST,labels_loaded=False,initial_sha256=initial_hash))



def main():
    global LAST, OUT, READOUTS
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',default=[6,5,7])
    parser.add_argument('--variant',choices=['graph','full','both'],default='full')
    parser.add_argument('--out',type=Path,default=ROOT/'runs')
    parser.add_argument('--epochs',type=int,default=300)
    parser.add_argument('--delay',type=int,default=50)
    parser.add_argument('--weight',type=float,default=1.)
    parser.add_argument('--temperature',type=float,default=.05)
    args=parser.parse_args()
    if not __debug__ or not torch.cuda.is_available():
        raise RuntimeError('Run with CUDA and without python -O')
    LAST=args.epochs
    for filename, expected in e.read(ROOT/'inputs.json').items():
        if hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Unexpected data or checkpoint: {filename}')
    READOUTS={LAST,100,200}
    torch.set_num_threads(2)
    device=torch.device('cuda')
    with np.load(ROOT/'data/raw_unaligned.npz') as f:
        old.original.r.RAW=f['probabilities']
    with np.load(ROOT/'data/graph_support2.npz') as f:
        old.original.GRAPH=dict(f)
    old.original.CHOICE=dict(mode='anchor',threshold=.95)
    views=e.features_only(device)
    for seed in args.seeds:
        OUT=args.out.resolve()/f's{seed}'
        OUT.mkdir(parents=True,exist_ok=True)
        for arm in (['graph','full'] if args.variant=='both' else [args.variant]):
            cfg=Settings(seed=seed,device='cuda',epochs=LAST,positive='consensus',scale='fixed',alpha=1.,
                         start='off' if arm=='graph' else 'delay',delay=args.delay,
                         weight=args.weight,temperature=args.temperature)
            cfg.validate()
            folder=OUT/arm
            folder.mkdir(parents=True,exist_ok=True)
            config=folder/'config.json'
            if config.exists() and e.read(config)!=vars(cfg):
                raise ValueError('Configuration changed. Select a new --out directory.')
            e.save(config,vars(cfg))
            initial=fresh_initial(seed,views,device)
            train_arm(seed,arm,initial,views,device,cfg)

if __name__=='__main__':
    main()
