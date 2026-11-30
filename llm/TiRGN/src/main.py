import argparse
import itertools
import os
import sys
import time
import pickle

# Make both project-root packages (rgcn, src) importable when this file is
# executed directly from either the project root or the src directory.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import dgl
import numpy as np
import torch
from tqdm import tqdm
import random
sys.path.append("..")
from rgcn import utils
from rgcn.utils import build_sub_graph
from src.rrgcn import RecurrentRGCN
from src.hyperparameter_range import *
import torch.nn.modules.rnn
from collections import defaultdict
from rgcn.knowledge_graph import _read_triplets_as_list
import scipy.sparse as sp




def get_shift_memory_path():
    if getattr(args, 'shift_memory_path', None):
        return args.shift_memory_path
    return '../data/{}/tem_shift/relation_shift_memory.pkl'.format(args.dataset)


def load_shift_memory_rows(seq_idx, use_cuda):
    """Load relation-aware LANTERN shift memory rows."""
    if not getattr(args, 'use_shift_memory', False):
        return None

    path = get_shift_memory_path()
    if not os.path.exists(path):
        return None

    if not hasattr(load_shift_memory_rows, "_memory"):
        with open(path, "rb") as f:
            load_shift_memory_rows._memory = pickle.load(f)

    rows = []
    for idx in seq_idx:
        # idx = subject*(2R)+relation_with_inverse
        s = int(idx // (2 * args.num_rels_for_shift))
        r = int(idx % (2 * args.num_rels_for_shift))
        rows.append(load_shift_memory_rows._memory.get((s, r), {}))

    mat = torch.zeros((len(rows), args.shift_num_entities))
    for i, row in enumerate(rows):
        for o, v in row.items():
            if int(o) < args.shift_num_entities:
                mat[i, int(o)] = float(v)

    if use_cuda:
        mat = mat.cuda()
    return mat

# -------------------------------------------------------------------------
# TEM-LLM V2 helper functions
# -------------------------------------------------------------------------
TEM_MISSING_WARNED = set()


def get_tem_memory_dir():
    """Directory that stores tail_tem_{time}.npz files."""
    if getattr(args, 'tem_memory_dir', None):
        return args.tem_memory_dir
    return '../data/{}/tem_history'.format(args.dataset)


def load_tem_history_rows(time_key, seq_idx, use_cuda):
    """Load query-aligned TEM memory rows for entity prediction."""
    if not getattr(args, 'use_tem', False):
        return None

    tem_dir = get_tem_memory_dir()
    tem_path = os.path.join(tem_dir, 'tail_tem_{}.npz'.format(time_key))
    if not os.path.exists(tem_path):
        msg = 'TEM memory file not found: {}'.format(tem_path)
        if getattr(args, 'tem_strict', False):
            raise FileNotFoundError(msg)
        if tem_path not in TEM_MISSING_WARNED:
            print('[TEM-LLM Warning] {}. Fallback to original TiRGN entity score.'.format(msg))
            TEM_MISSING_WARNED.add(tem_path)
        return None

    all_tem_seq = sp.load_npz(tem_path)
    tem_seq = torch.Tensor(all_tem_seq[seq_idx].todense())
    if use_cuda:
        tem_seq = tem_seq.cuda()
    return tem_seq


def get_tem_rel_memory_dir():
    """Directory that stores rel_tem_{time}.npz files."""
    if getattr(args, 'tem_rel_memory_dir', None):
        return args.tem_rel_memory_dir
    if getattr(args, 'tem_memory_dir', None):
        return args.tem_memory_dir
    return '../data/{}/tem_full'.format(args.dataset)


def load_tem_rel_history_rows(time_key, rel_seq_idx, use_cuda):
    """Load query-aligned TEM memory rows for relation prediction."""
    if not getattr(args, 'use_tem_rel', False):
        return None

    tem_dir = get_tem_rel_memory_dir()
    tem_path = os.path.join(tem_dir, 'rel_tem_{}.npz'.format(time_key))
    if not os.path.exists(tem_path):
        msg = 'Relation TEM memory file not found: {}'.format(tem_path)
        if getattr(args, 'tem_strict', False):
            raise FileNotFoundError(msg)
        if tem_path not in TEM_MISSING_WARNED:
            print('[TEM-LLM Warning] {}. Fallback to original TiRGN relation score.'.format(msg))
            TEM_MISSING_WARNED.add(tem_path)
        return None

    all_tem_seq = sp.load_npz(tem_path)
    tem_seq = torch.Tensor(all_tem_seq[rel_seq_idx].todense())
    if use_cuda:
        tem_seq = tem_seq.cuda()
    return tem_seq


def get_tem_rule_memory_dir():
    """Directory that stores tail_rule_{time}.npz files."""
    if getattr(args, 'tem_rule_memory_dir', None):
        return args.tem_rule_memory_dir
    return '../data/{}/tem_rule_v2_balanced'.format(args.dataset)


def load_tem_rule_history_rows(time_key, seq_idx, use_cuda):
    """Load query-aligned rule-aware TEM rows for entity reranking."""
    if not getattr(args, 'use_tem_rule', False):
        return None
    tem_dir = get_tem_rule_memory_dir()
    tem_path = os.path.join(tem_dir, 'tail_rule_{}.npz'.format(time_key))
    if not os.path.exists(tem_path):
        msg = 'Rule TEM memory file not found: {}'.format(tem_path)
        if getattr(args, 'tem_strict', False):
            raise FileNotFoundError(msg)
        if tem_path not in TEM_MISSING_WARNED:
            print('[TEM-LLM Warning] {}. Fallback without rule rerank.'.format(msg))
            TEM_MISSING_WARNED.add(tem_path)
        return None
    all_tem_seq = sp.load_npz(tem_path)
    tem_seq = torch.Tensor(all_tem_seq[seq_idx].todense())
    if use_cuda:
        tem_seq = tem_seq.cuda()
    return tem_seq


def get_tem_2hop_memory_dir():
    """Directory that stores tail_2hop_{time}.npz files."""
    if getattr(args, 'tem_2hop_memory_dir', None):
        return args.tem_2hop_memory_dir
    return '../data/{}/tem_2hop'.format(args.dataset)


def load_tem_2hop_history_rows(time_key, seq_idx, use_cuda):
    """Load query-aligned 2-hop TEM rows for entity reranking."""
    if not getattr(args, 'use_tem_2hop', False):
        return None
    tem_dir = get_tem_2hop_memory_dir()
    tem_path = os.path.join(tem_dir, 'tail_2hop_{}.npz'.format(time_key))
    if not os.path.exists(tem_path):
        msg = '2-hop TEM memory file not found: {}'.format(tem_path)
        if getattr(args, 'tem_strict', False):
            raise FileNotFoundError(msg)
        if tem_path not in TEM_MISSING_WARNED:
            print('[TEM-LLM Warning] {}. Fallback without 2-hop rerank.'.format(msg))
            TEM_MISSING_WARNED.add(tem_path)
        return None
    all_tem_seq = sp.load_npz(tem_path)
    tem_seq = torch.Tensor(all_tem_seq[seq_idx].todense())
    if use_cuda:
        tem_seq = tem_seq.cuda()
    return tem_seq


def test(model, history_list, test_list, num_rels, num_nodes, use_cuda, all_ans_list, all_ans_r_list, model_name, static_graph, time_list, history_time_nogt, mode):
    ranks_raw, ranks_filter, mrr_raw_list, mrr_filter_list = [], [], [], []
    ranks_raw_r, ranks_filter_r, mrr_raw_list_r, mrr_filter_list_r = [], [], [], []

    idx = 0
    if mode == "test":
        # test mode: load parameter form file
        if use_cuda:
            checkpoint = torch.load(model_name, map_location=torch.device(args.gpu))
        else:
            checkpoint = torch.load(model_name, map_location=torch.device('cpu'))
        print("Load Model name: {}. Using best epoch : {}".format(model_name, checkpoint['epoch']))  # use best stat checkpoint
        print("\n"+"-"*10+"start testing"+"-"*10+"\n")
        model.load_state_dict(checkpoint['state_dict'])

    model.eval()
    # do not have inverse relation in test input
    input_list = [snap for snap in history_list[-args.test_history_len:]]

    if args.multi_step:
        all_tail_seq = sp.load_npz(
            '../data/{}/history/tail_history_{}.npz'.format(args.dataset, history_time_nogt))
        # rel
        all_rel_seq = sp.load_npz(
            '../data/{}/history/rel_history_{}.npz'.format(args.dataset, history_time_nogt))

    for time_idx, test_snap in enumerate(tqdm(test_list)):
        history_glist = [build_sub_graph(num_nodes, num_rels, g, use_cuda, args.gpu) for g in input_list]
        test_triples_input = torch.LongTensor(test_snap).cuda() if use_cuda else torch.LongTensor(test_snap)
        if use_cuda:
            test_triples_input = test_triples_input.to(args.gpu)

        # get history
        histroy_data = test_triples_input
        inverse_histroy_data = histroy_data[:, [2, 1, 0, 3]]
        inverse_histroy_data[:, 1] = inverse_histroy_data[:, 1] + num_rels
        histroy_data = torch.cat([histroy_data, inverse_histroy_data])
        histroy_data = histroy_data.cpu().numpy()
        if args.multi_step:
            seq_idx = histroy_data[:, 0] * num_rels * 2 + histroy_data[:, 1]
            tail_seq = torch.Tensor(all_tail_seq[seq_idx].todense())
            one_hot_tail_seq = tail_seq.masked_fill(tail_seq != 0, 1)
            # rel
            rel_seq_idx = histroy_data[:, 0] * num_nodes + histroy_data[:, 2]
            rel_seq = torch.Tensor(all_rel_seq[rel_seq_idx].todense())
            one_hot_rel_seq = rel_seq.masked_fill(rel_seq != 0, 1)
            tem_time_key = history_time_nogt
        else:
            all_tail_seq = sp.load_npz(
                '../data/{}/history/tail_history_{}.npz'.format(args.dataset, time_list[time_idx]))
            seq_idx = histroy_data[:, 0] * num_rels * 2 + histroy_data[:, 1]
            tail_seq = torch.Tensor(all_tail_seq[seq_idx].todense())
            one_hot_tail_seq = tail_seq.masked_fill(tail_seq != 0, 1)
            # rel
            all_rel_seq = sp.load_npz(
                '../data/{}/history/rel_history_{}.npz'.format(args.dataset, time_list[time_idx]))
            rel_seq_idx = histroy_data[:, 0] * num_nodes + histroy_data[:, 2]
            rel_seq = torch.Tensor(all_rel_seq[rel_seq_idx].todense())
            one_hot_rel_seq = rel_seq.masked_fill(rel_seq != 0, 1)
            tem_time_key = time_list[time_idx]

        # TEM-LLM: query-aligned external temporal memories.
        tem_seq = load_tem_history_rows(tem_time_key, seq_idx, use_cuda)
        tem_rel_seq = load_tem_rel_history_rows(tem_time_key, rel_seq_idx, use_cuda)
        tem_rule_seq = load_tem_rule_history_rows(tem_time_key, seq_idx, use_cuda)
        tem_2hop_seq = load_tem_2hop_history_rows(tem_time_key, seq_idx, use_cuda)
        shift_seq = load_shift_memory_rows(seq_idx, use_cuda)

        if use_cuda:
            one_hot_tail_seq = one_hot_tail_seq.cuda()
            one_hot_rel_seq = one_hot_rel_seq.cuda()

        test_triples, final_score, final_r_score = model.predict(
            history_glist,
            num_rels,
            static_graph,
            test_triples_input,
            one_hot_tail_seq,
            one_hot_rel_seq,
            use_cuda,
            tem_history_vocabulary=tem_seq,
            tem_lambda=args.tem_lambda,
            tem_eps=args.tem_eps,
            tem_rel_history_vocabulary=tem_rel_seq,
            tem_rel_lambda=args.tem_rel_lambda,
            tem_gate_mode=args.tem_gate_mode,
            tem_gate_scale=args.tem_gate_scale,
            tem_gate_max=args.tem_gate_max,
            tem_debug=args.tem_debug,
            tem_rule_history_vocabulary=tem_rule_seq,
            tem_rule_lambda=args.tem_rule_lambda,
            tem_rule_topk=args.tem_rule_topk,
            tem_rule_eta=args.tem_rule_eta,
            tem_2hop_history_vocabulary=tem_2hop_seq,
            tem_2hop_lambda=args.tem_2hop_lambda,
            tem_2hop_topk=args.tem_2hop_topk,
            tem_2hop_eta=args.tem_2hop_eta,
            shift_memory_vocabulary=shift_seq,
            shift_lambda=args.shift_lambda,
            use_shift_memory=args.use_shift_memory,
            tem_rerank=args.tem_rerank,
            tem_rerank_topk_base=args.tem_rerank_topk_base,
            tem_rule_adaptive=args.tem_rule_adaptive,
            tem_rule_min_evidence=args.tem_rule_min_evidence,
            tem_rule_margin_threshold=args.tem_rule_margin_threshold,
            tem_rule_gate_alpha=args.tem_rule_gate_alpha,
            tem_rule_gate_beta=args.tem_rule_gate_beta,
            tem_rule_gate_floor=args.tem_rule_gate_floor,
            tem_rule_rank_fusion=args.tem_rule_rank_fusion,
            tem_rule_rrf_k=args.tem_rule_rrf_k,
            tem_rule_norm=args.tem_rule_norm,
            tem_rule_protect_top1=args.tem_rule_protect_top1,
            tem_rule_protect_margin=args.tem_rule_protect_margin
        )

        mrr_filter_snap_r, mrr_snap_r, rank_raw_r, rank_filter_r = utils.get_total_rank(test_triples, final_r_score, all_ans_r_list[time_idx], eval_bz=1000, rel_predict=1)
        mrr_filter_snap, mrr_snap, rank_raw, rank_filter = utils.get_total_rank(test_triples, final_score, all_ans_list[time_idx], eval_bz=1000, rel_predict=0)

        # used to global statistic
        ranks_raw.append(rank_raw)
        ranks_filter.append(rank_filter)
        # used to show slide results
        mrr_raw_list.append(mrr_snap)
        mrr_filter_list.append(mrr_filter_snap)

        # relation rank
        ranks_raw_r.append(rank_raw_r)
        ranks_filter_r.append(rank_filter_r)
        mrr_raw_list_r.append(mrr_snap_r)
        mrr_filter_list_r.append(mrr_filter_snap_r)

        # reconstruct history graph list
        if args.multi_step:
            if not args.relation_evaluation:    
                predicted_snap = utils.construct_snap(test_triples, num_nodes, num_rels, final_score, args.topk)
            else:
                predicted_snap = utils.construct_snap_r(test_triples, num_nodes, num_rels, final_r_score, args.topk)
            if len(predicted_snap):
                input_list.pop(0)
                input_list.append(predicted_snap)
        else:
            input_list.pop(0)
            input_list.append(test_snap)
        idx += 1
    
    mrr_raw, hit_result_raw = utils.stat_ranks(ranks_raw, "raw_ent")
    mrr_filter, hit_result_filter = utils.stat_ranks(ranks_filter, "filter_ent")
    mrr_raw_r, hit_result_raw_r = utils.stat_ranks(ranks_raw_r, "raw_rel")
    mrr_filter_r, hit_result_filter_r = utils.stat_ranks(ranks_filter_r, "filter_rel")
    return mrr_raw, mrr_filter, mrr_raw_r, mrr_filter_r, hit_result_raw, hit_result_filter, hit_result_raw_r, hit_result_filter_r


def run_experiment(args, history_len=None, n_layers=None, dropout=None, n_bases=None, angle=None, history_rate=None):
    # load configuration for grid search the best configuration
    if history_len:
        args.train_history_len = history_len
        args.test_history_len = history_len
    if n_layers:
        args.n_layers = n_layers
    if dropout:
        args.dropout = dropout
    if n_bases:
        args.n_bases = n_bases
    if angle:
        args.angle = angle
    if history_rate:
        args.history_rate = history_rate
    mrr_raw = None
    mrr_filter = None
    mrr_raw_r = None
    mrr_filter_r = None
    hit_result_raw = None
    hit_result_filter = None
    hit_result_raw_r = None
    hit_result_filter_r = None

    # load graph data
    print("loading graph data")
    data = utils.load_data(args.dataset)   # 得到data类
    train_list, train_times = utils.split_by_time(data.train)   # 划分为snapshots，逐时间步的数据集
    valid_list, valid_times = utils.split_by_time(data.valid)
    test_list, test_times = utils.split_by_time(data.test)

    num_nodes = data.num_nodes
    num_rels = data.num_rels
    if args.dataset == "ICEWS14s":
        num_times = len(train_list) + len(valid_list) + len(test_list) + 1
    else:
        num_times = len(train_list) + len(valid_list) + len(test_list)
    time_interval = train_times[1]-train_times[0]
    print("num_times", num_times, "--------------", time_interval)
    history_val_time_nogt = valid_times[0]
    history_test_time_nogt = test_times[0]
    if args.multi_step:
        print("val only use global history before:", history_val_time_nogt)
        print("test only use global history before:", history_test_time_nogt)

    all_ans_list_test = utils.load_all_answers_for_time_filter(data.test, num_rels, num_nodes, False)
    all_ans_list_r_test = utils.load_all_answers_for_time_filter(data.test, num_rels, num_nodes, True)
    all_ans_list_valid = utils.load_all_answers_for_time_filter(data.valid, num_rels, num_nodes, False)
    all_ans_list_r_valid = utils.load_all_answers_for_time_filter(data.valid, num_rels, num_nodes, True)

    model_name = "gl_rate_{}-{}-{}-{}-ly{}-dilate{}-his{}-weight_{}-discount_{}-angle_{}-dp{}_{}_{}_{}-gpu{}-{}"\
        .format(args.history_rate, args.dataset, args.encoder, args.decoder, args.n_layers, args.dilate_len, args.train_history_len, args.weight, args.discount, args.angle,
                args.dropout, args.input_dropout, args.hidden_dropout, args.feat_dropout, args.gpu, args.save)
    model_state_file = os.path.join('../models/', model_name)
    print("Sanity Check: stat name : {}".format(model_state_file))
    print("Sanity Check: Is cuda available ? {}".format(torch.cuda.is_available()))

    use_cuda = args.gpu >= 0 and torch.cuda.is_available()

    if args.add_static_graph:
        static_triples = np.array(_read_triplets_as_list("../data/" + args.dataset + "/e-w-graph.txt", {}, {}, load_time=False))
        num_static_rels = len(np.unique(static_triples[:, 1]))
        num_words = len(np.unique(static_triples[:, 2]))
        static_triples[:, 2] = static_triples[:, 2] + num_nodes 
        static_node_id = torch.from_numpy(np.arange(num_words + data.num_nodes)).view(-1, 1).long().cuda(args.gpu) \
            if use_cuda else torch.from_numpy(np.arange(num_words + data.num_nodes)).view(-1, 1).long()
    else:
        num_static_rels, num_words, static_triples, static_graph = 0, 0, [], None

    # create stat
    model = RecurrentRGCN(args.decoder,
                          args.encoder,
                        num_nodes,
                        num_rels,
                        num_static_rels,
                        num_words,
                        num_times,
                        time_interval,
                        args.n_hidden,
                        args.opn,
                        args.history_rate,
                        sequence_len=args.train_history_len,
                        num_bases=args.n_bases,
                        num_basis=args.n_basis,
                        num_hidden_layers=args.n_layers,
                        dropout=args.dropout,
                        self_loop=args.self_loop,
                        skip_connect=args.skip_connect,
                        layer_norm=args.layer_norm,
                        input_dropout=args.input_dropout,
                        hidden_dropout=args.hidden_dropout,
                        feat_dropout=args.feat_dropout,
                        aggregation=args.aggregation,
                        weight=args.weight,
                        discount=args.discount,
                        angle=args.angle,
                        use_static=args.add_static_graph,
                        entity_prediction=args.entity_prediction,
                        relation_prediction=args.relation_prediction,
                        use_cuda=use_cuda,
                        gpu = args.gpu,
                        analysis=args.run_analysis,
                        tem_mode=args.tem_mode)

    if use_cuda:
        torch.cuda.set_device(args.gpu)
        model.cuda()

    if args.add_static_graph:
        static_graph = build_sub_graph(len(static_node_id), num_static_rels, static_triples, use_cuda, args.gpu)

    # optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)


    if args.test and os.path.exists(model_state_file):
        mrr_raw, mrr_filter, mrr_raw_r, mrr_filter_r, hit_result_raw, hit_result_filter, hit_result_raw_r, hit_result_filter_r = test(model,
                                                            train_list+valid_list, 
                                                            test_list, 
                                                            num_rels, 
                                                            num_nodes, 
                                                            use_cuda, 
                                                            all_ans_list_test, 
                                                            all_ans_list_r_test, 
                                                            model_state_file, 
                                                            static_graph,
                                                            test_times,
                                                            history_test_time_nogt,
                                                            "test")
    elif args.test and not os.path.exists(model_state_file):
        print("--------------{} not exist, Change mode to train and generate stat for testing----------------\n".format(model_state_file))
    else:
        print("----------------------------------------start training----------------------------------------\n")
        best_mrr = 0
        for epoch in range(args.n_epochs):
            model.train()
            losses = []
            losses_e = []
            losses_r = []
            losses_static = []

            idx = [_ for _ in range(len(train_list))]
            random.shuffle(idx)

            for train_sample_num in tqdm(idx):
                if train_sample_num == 0: continue
                output = train_list[train_sample_num:train_sample_num+1]
                if train_sample_num - args.train_history_len<0:
                    input_list = train_list[0: train_sample_num]
                else:
                    input_list = train_list[train_sample_num - args.train_history_len: train_sample_num]

                # generate history graph
                history_glist = [build_sub_graph(num_nodes, num_rels, snap, use_cuda, args.gpu) for snap in input_list]
                output = [torch.from_numpy(_).long().cuda() for _ in output] if use_cuda else [torch.from_numpy(_).long() for _ in output]

                # history load
                histroy_data = output[0]
                inverse_histroy_data = histroy_data[:, [2, 1, 0, 3]]
                inverse_histroy_data[:, 1] = inverse_histroy_data[:, 1] + num_rels
                histroy_data = torch.cat([histroy_data, inverse_histroy_data])
                histroy_data = histroy_data.cpu().numpy()
                # tail
                all_tail_seq = sp.load_npz(
                    '../data/{}/history/tail_history_{}.npz'.format(args.dataset, train_times[train_sample_num]))
                seq_idx = histroy_data[:, 0] * num_rels * 2 + histroy_data[:, 1]
                tail_seq = torch.Tensor(all_tail_seq[seq_idx].todense())
                one_hot_tail_seq = tail_seq.masked_fill(tail_seq != 0, 1)
                # rel
                all_rel_seq = sp.load_npz(
                    '../data/{}/history/rel_history_{}.npz'.format(args.dataset, train_times[train_sample_num]))
                rel_seq_idx = histroy_data[:, 0] * num_nodes + histroy_data[:, 2]
                rel_seq = torch.Tensor(all_rel_seq[rel_seq_idx].todense())
                one_hot_rel_seq = rel_seq.masked_fill(rel_seq != 0, 1)
                if use_cuda:
                    one_hot_tail_seq = one_hot_tail_seq.cuda()
                    one_hot_rel_seq = one_hot_rel_seq.cuda()

                loss_e, loss_r, loss_static = model.get_loss(history_glist, output[0], static_graph, one_hot_tail_seq, one_hot_rel_seq, use_cuda)
                loss = args.task_weight*loss_e + (1-args.task_weight)*loss_r + loss_static

                losses.append(loss.item())
                losses_e.append(loss_e.item())
                losses_r.append(loss_r.item())
                losses_static.append(loss_static.item())

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)  # clip gradients
                optimizer.step()
                optimizer.zero_grad()

            print("Epoch {:04d} | Ave Loss: {:.4f} | entity-relation-static:{:.4f}-{:.4f}-{:.4f} Best MRR {:.4f} | Model {} "
                  .format(epoch, np.mean(losses), np.mean(losses_e), np.mean(losses_r), np.mean(losses_static), best_mrr, model_name))

            # validation
            if epoch and epoch % args.evaluate_every == 0:
                mrr_raw, mrr_filter, mrr_raw_r, mrr_filter_r, hit_result_raw, hit_result_filter, hit_result_raw_r, hit_result_filter_r = test(model,
                                                                    train_list, 
                                                                    valid_list, 
                                                                    num_rels, 
                                                                    num_nodes, 
                                                                    use_cuda, 
                                                                    all_ans_list_valid, 
                                                                    all_ans_list_r_valid, 
                                                                    model_state_file, 
                                                                    static_graph,
                                                                    valid_times,
                                                                    history_val_time_nogt,
                                                                    mode="train")
                
                if not args.relation_evaluation:  # entity prediction evalution
                    if mrr_raw < best_mrr:
                        if epoch >= args.n_epochs:
                            break
                    else:
                        best_mrr = mrr_raw
                        torch.save({'state_dict': model.state_dict(), 'epoch': epoch}, model_state_file)
                else:
                    if mrr_raw_r < best_mrr:
                        if epoch >= args.n_epochs:
                            break
                    else:
                        best_mrr = mrr_raw_r
                        torch.save({'state_dict': model.state_dict(), 'epoch': epoch}, model_state_file)
        mrr_raw, mrr_filter, mrr_raw_r, mrr_filter_r, hit_result_raw, hit_result_filter, hit_result_raw_r, hit_result_filter_r = test(model,
                                                            train_list+valid_list,
                                                            test_list, 
                                                            num_rels, 
                                                            num_nodes, 
                                                            use_cuda, 
                                                            all_ans_list_test, 
                                                            all_ans_list_r_test, 
                                                            model_state_file, 
                                                            static_graph,
                                                            test_times,
                                                            history_test_time_nogt,
                                                            mode="test")
    return mrr_raw, mrr_filter, mrr_raw_r, mrr_filter_r, hit_result_raw, hit_result_filter, hit_result_raw_r, hit_result_filter_r


if __name__ == '__main__':
    import warnings
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description='TIRGN')

    parser.add_argument("--gpu", type=int, default=-1,
                        help="gpu")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="batch-size")
    parser.add_argument("-d", "--dataset", type=str, required=True,
                        help="dataset to use")
    parser.add_argument("--test", action='store_true', default=False,
                        help="load stat from dir and directly test")
    parser.add_argument("--run-analysis", action='store_true', default=False,
                        help="print log info")
    parser.add_argument("--run-statistic", action='store_true', default=False,
                        help="statistic the result")
    parser.add_argument("--multi-step", action='store_true', default=False,
                        help="do multi-steps inference without ground truth")
    parser.add_argument("--topk", type=int, default=50,
                        help="choose top k entities as results when do multi-steps without ground truth")
    parser.add_argument("--add-static-graph",  action='store_true', default=False,
                        help="use the info of static graph")
    parser.add_argument("--add-rel-word", action='store_true', default=False,
                        help="use words in relaitons")
    parser.add_argument("--relation-evaluation", action='store_true', default=False,
                        help="save model accordding to the relation evalution")

    # configuration for encoder RGCN stat
    parser.add_argument("--weight", type=float, default=1,
                        help="weight of static constraint")
    parser.add_argument("--task-weight", type=float, default=0.7,
                        help="weight of entity prediction task")
    parser.add_argument("--discount", type=float, default=1,
                        help="discount of weight of static constraint")
    parser.add_argument("--angle", type=int, default=10,
                        help="evolution speed")

    parser.add_argument("--encoder", type=str, default="uvrgcn",
                        help="method of encoder")
    parser.add_argument("--aggregation", type=str, default="none",
                        help="method of aggregation")
    parser.add_argument("--dropout", type=float, default=0.2,
                        help="dropout probability")
    parser.add_argument("--skip-connect", action='store_true', default=False,
                        help="whether to use skip connect in a RGCN Unit")
    parser.add_argument("--n-hidden", type=int, default=200,
                        help="number of hidden units")
    parser.add_argument("--opn", type=str, default="sub",
                        help="opn of compgcn")

    parser.add_argument("--n-bases", type=int, default=100,
                        help="number of weight blocks for each relation")
    parser.add_argument("--n-basis", type=int, default=100,
                        help="number of basis vector for compgcn")
    parser.add_argument("--n-layers", type=int, default=2,
                        help="number of propagation rounds")
    parser.add_argument("--self-loop", action='store_true', default=True,
                        help="perform layer normalization in every layer of gcn ")
    parser.add_argument("--layer-norm", action='store_true', default=False,
                        help="perform layer normalization in every layer of gcn ")
    parser.add_argument("--relation-prediction", action='store_true', default=False,
                        help="add relation prediction loss")
    parser.add_argument("--entity-prediction", action='store_true', default=False,
                        help="add entity prediction loss")
    parser.add_argument("--split_by_relation", action='store_true', default=False,
                        help="do relation prediction")

    # configuration for stat training
    parser.add_argument("--n-epochs", type=int, default=500,
                        help="number of minimum training epochs on each time step")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="learning rate")
    parser.add_argument("--grad-norm", type=float, default=1.0,
                        help="norm to clip gradient to")

    # configuration for evaluating
    parser.add_argument("--evaluate-every", type=int, default=20,
                        help="perform evaluation every n epochs")

    # configuration for decoder
    parser.add_argument("--decoder", type=str, default="convtranse",
                        help="method of decoder")
    parser.add_argument("--input-dropout", type=float, default=0.2,
                        help="input dropout for decoder ")
    parser.add_argument("--hidden-dropout", type=float, default=0.2,
                        help="hidden dropout for decoder")
    parser.add_argument("--feat-dropout", type=float, default=0.2,
                        help="feat dropout for decoder")

    # configuration for sequences stat
    parser.add_argument("--train-history-len", type=int, default=10,
                        help="history length")
    parser.add_argument("--test-history-len", type=int, default=20,
                        help="history length for test")
    parser.add_argument("--dilate-len", type=int, default=1,
                        help="dilate history graph")

    # configuration for optimal parameters
    parser.add_argument("--grid-search", action='store_true', default=False,
                        help="perform grid search for best configuration")
    parser.add_argument("-tune", "--tune", type=str, default="history_len,n_layers,dropout,n_bases,angle,history_rate",
                        help="stat to use")
    parser.add_argument("--num-k", type=int, default=500,
                        help="number of triples generated")

    # configuration for global history
    parser.add_argument("--history-rate", type=float, default=0.3,
                        help="history rate")

    # configuration for TEM-LLM V2 memory fusion and mode switch
    parser.add_argument("--tem-mode", type=str, default="full",
                        choices=["full", "v1", "v2", "none"],
                        help="TEM-LLM mode: full = verified Full TEM, v1 = aggressive logboost, v2 = conservative residual")
    parser.add_argument("--use-tem", action='store_true', default=False,
                        help="use TEM memory score in entity prediction")
    parser.add_argument("--tem-memory-dir", type=str, default=None,
                        help="directory of tail_tem_{time}.npz files; default: ../data/{dataset}/tem_history")
    parser.add_argument("--tem-lambda", type=float, default=0.15,
                        help="entity TEM fusion weight")
    parser.add_argument("--tem-eps", type=float, default=1e-12,
                        help="epsilon for numerical stability in TEM score fusion")
    parser.add_argument("--tem-strict", action='store_true', default=False,
                        help="raise error if a required TEM file is missing")
    parser.add_argument("--use-tem-rel", action='store_true', default=False,
                        help="use relation TEM memory score in relation prediction")
    parser.add_argument("--tem-rel-memory-dir", type=str, default=None,
                        help="directory of rel_tem_{time}.npz files; default follows --tem-memory-dir or ../data/{dataset}/tem_full")
    parser.add_argument("--tem-rel-lambda", type=float, default=0.08,
                        help="relation TEM fusion weight")
    parser.add_argument("--tem-gate-mode", type=str, default="hybrid",
                        choices=["fixed", "coverage", "confidence", "entropy", "hybrid"],
                        help="query-adaptive memory gate mode for full TEM")
    parser.add_argument("--tem-gate-scale", type=float, default=0.3,
                        help="scale for adaptive gate")
    parser.add_argument("--tem-gate-max", type=float, default=-1.0,
                        help="optional upper bound for adaptive gate; negative disables bound")
    parser.add_argument("--tem-debug", action='store_true', default=False,
                        help="print TEM fusion diagnostics")

    # configuration for rule-aware / 2-hop candidate reranking
    parser.add_argument("--tem-rerank", action='store_true', default=False,
                        help="enable TopK candidate reranking with rule-aware and/or 2-hop TEM memories")
    parser.add_argument("--tem-rerank-topk-base", type=int, default=500,
                        help="number of Full TEM top candidates kept in reranking candidate union")
    parser.add_argument("--use-tem-rule", action='store_true', default=False,
                        help="use rule-aware temporal memory for candidate reranking")
    parser.add_argument("--tem-rule-memory-dir", type=str, default=None,
                        help="directory of tail_rule_{time}.npz files; default: ../data/{dataset}/tem_rule_v2_balanced")
    parser.add_argument("--tem-rule-lambda", type=float, default=0.08,
                        help="log-boost strength for rule-aware memory")
    parser.add_argument("--tem-rule-topk", type=int, default=100,
                        help="number of rule-memory top candidates used per query")
    parser.add_argument("--tem-rule-eta", type=float, default=10.0,
                        help="log-boost scale for rule-aware memory")
    parser.add_argument("--tem-rule-adaptive", action='store_true', default=False,
                        help="enable query-adaptive rule gate based on rule evidence and base uncertainty")
    parser.add_argument("--tem-rule-min-evidence", type=float, default=0.005,
                        help="minimum normalized rule evidence threshold for adaptive rule gate")
    parser.add_argument("--tem-rule-margin-threshold", type=float, default=0.05,
                        help="base log-probability top1-top2 margin threshold for adaptive rule gate")
    parser.add_argument("--tem-rule-gate-alpha", type=float, default=20.0,
                        help="rule evidence gate sharpness for adaptive reranking")
    parser.add_argument("--tem-rule-gate-beta", type=float, default=20.0,
                        help="base uncertainty gate sharpness for adaptive reranking")
    parser.add_argument("--tem-rule-gate-floor", type=float, default=0.10,
                        help="lower bound of adaptive rule gate, preserving weak rule effect")
    parser.add_argument("--tem-rule-rank-fusion", action='store_true', default=False,
                        help="use reciprocal-rank-fusion style rule boost instead of log1p score boost")
    parser.add_argument("--tem-rule-rrf-k", type=int, default=60,
                        help="RRF k used when --tem-rule-rank-fusion is enabled")
    parser.add_argument("--tem-rule-norm", type=str, default="sum",
                        choices=["sum", "max", "logsum", "sqrt_sum"],
                        help="row-wise normalization mode for rule/2-hop memories")
    parser.add_argument("--tem-rule-protect-top1", action='store_true', default=False,
                        help="disable reranking for queries with confident Full-TEM top1 prediction")
    parser.add_argument("--tem-rule-protect-margin", type=float, default=0.20,
                        help="log-probability margin threshold for --tem-rule-protect-top1")
    parser.add_argument("--use-tem-2hop", action='store_true', default=False,
                        help="use 2-hop temporal path memory for candidate reranking")
    parser.add_argument("--tem-2hop-memory-dir", type=str, default=None,
                        help="directory of tail_2hop_{time}.npz files; default: ../data/{dataset}/tem_2hop")
    parser.add_argument("--tem-2hop-lambda", type=float, default=0.03,
                        help="log-boost strength for 2-hop memory")
    parser.add_argument("--tem-2hop-topk", type=int, default=50,
                        help="number of 2-hop memory top candidates used per query")
    parser.add_argument("--tem-2hop-eta", type=float, default=5.0,
                        help="log-boost scale for 2-hop memory")

    parser.add_argument("--use-shift-memory", action='store_true', default=False,
                        help="enable LANTERN relation-aware shift memory")
    parser.add_argument("--shift-memory-path", type=str, default=None,
                        help="path to relation_shift_memory.pkl")
    parser.add_argument("--shift-lambda", type=float, default=0.5,
                        help="shift memory log boost strength")
    parser.add_argument("--shift-num-entities", type=int, default=7128)
    parser.add_argument("--num-rels-for-shift", type=int, default=230)

    parser.add_argument("--save", type=str, default="one",
                        help="number of save")



    args = parser.parse_args()
    args.shift_num_entities = getattr(args, 'shift_num_entities', 7128)
    args.num_rels_for_shift = getattr(args, 'num_rels_for_shift', 230)
    print(args)
    if args.grid_search:
        out_log = '../results/{}.{}.gs'.format(args.dataset, args.encoder+"-"+args.decoder+"-"+args.save)
        o_f = open(out_log, 'w')
        print("** Grid Search **")
        o_f.write("** Grid Search **\n")
        hyperparameters = args.tune.split(',')

        if args.tune == '' or len(hyperparameters) < 1:
            print("No hyperparameter specified.")
            sys.exit(0)
        if args.dataset == "ICEWS14s":
            hp_range_ = hp_range
        if args.dataset == "WIKI":
            hp_range_ = hp_range_WIKI
        if args.dataset == "YAGO":
            hp_range_ = hp_range_YAGO
        if args.dataset == "ICEWS18":
            hp_range_ = hp_range_ICEWS18
        if args.dataset == "ICEWS05-15":
            hp_range_ = hp_range_ICEWS05_15
        if args.dataset == "GDELT":
            hp_range_ = hp_range_GDELT
        grid = hp_range_[hyperparameters[0]]
        for hp in hyperparameters[1:]:
            grid = itertools.product(grid, hp_range_[hp])
        hits_at_1s = {}
        hits_at_10s = {}
        mrrs = {}
        grid = list(grid)
        print('* {} hyperparameter combinations to try'.format(len(grid)))
        o_f.write('* {} hyperparameter combinations to try\n'.format(len(grid)))
        o_f.close()

        for i, grid_entry in enumerate(list(grid)):

            o_f = open(out_log, 'a')

            if not (type(grid_entry) is list or type(grid_entry) is list):
                grid_entry = [grid_entry]
            grid_entry = utils.flatten(grid_entry)
            print('\n\n* Hyperparameter Set {}:'.format(i))
            o_f.write('* Hyperparameter Set {}:\n'.format(i))
            signature = ''
            print(grid_entry)
            o_f.write("\t".join([str(_) for _ in grid_entry]) + "\n")
            # def run_experiment(args, n_hidden=None, n_layers=None, dropout=None, n_bases=None):
            args.test = False
            args.multi_step = False
            mrr_raw, mrr_filter, mrr_raw_r, mrr_filter_r, hit_result_raw, hit_result_filter, hit_result_raw_r, hit_result_filter_r = run_experiment(args, grid_entry[0], grid_entry[1], grid_entry[2], grid_entry[3], grid_entry[4], grid_entry[5])
            hits = [1, 3, 10]
            o_f.write("MRR (raw): {:.6f}\n".format(mrr_raw))
            for hit_i, hit in enumerate(hits):
                o_f.write("Hits (raw) @ {}: {:.6f}\n".format(hit, hit_result_raw[hit_i].item()))
            o_f.write("MRR (raw): {:.6f}\n".format(mrr_filter))
            for hit_i, hit in enumerate(hits):
                o_f.write("Hits (raw) @ {}: {:.6f}\n".format(hit, hit_result_filter[hit_i].item()))
            o_f.write("MRR (raw): {:.6f}\n".format(mrr_raw_r))
            for hit_i, hit in enumerate(hits):
                o_f.write("Hits (raw) @ {}: {:.6f}\n".format(hit, hit_result_raw_r[hit_i].item()))
            o_f.write("MRR (raw): {:.6f}\n".format(mrr_filter_r))
            for hit_i, hit in enumerate(hits):
                o_f.write("Hits (raw) @ {}: {:.6f}\n".format(hit, hit_result_filter_r[hit_i].item()))
            # no ground truth
            args.test = True
            args.topk = 0
            args.multi_step = True
            mrr_raw, mrr_filter, mrr_raw_r, mrr_filter_r, hit_result_raw, hit_result_filter, hit_result_raw_r, hit_result_filter_r = run_experiment(
                args, grid_entry[0], grid_entry[1], grid_entry[2], grid_entry[3], grid_entry[4], grid_entry[5])
            o_f.write("No ground truth result:\n")
            o_f.write("MRR (raw): {:.6f}\n".format(mrr_raw))
            for hit_i, hit in enumerate(hits):
                o_f.write("Hits (raw) @ {}: {:.6f}\n".format(hit, hit_result_raw[hit_i].item()))
            o_f.write("MRR (raw): {:.6f}\n".format(mrr_filter))
            for hit_i, hit in enumerate(hits):
                o_f.write("Hits (raw) @ {}: {:.6f}\n".format(hit, hit_result_filter[hit_i].item()))
            o_f.write("MRR (raw): {:.6f}\n".format(mrr_raw_r))
            for hit_i, hit in enumerate(hits):
                o_f.write("Hits (raw) @ {}: {:.6f}\n".format(hit, hit_result_raw_r[hit_i].item()))
            o_f.write("MRR (raw): {:.6f}\n".format(mrr_filter_r))
            for hit_i, hit in enumerate(hits):
                o_f.write("Hits (raw) @ {}: {:.6f}\n".format(hit, hit_result_filter_r[hit_i].item()))

    # single run
    else:
        run_experiment(args)
    sys.exit()



