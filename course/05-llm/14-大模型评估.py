import re
import random
import math
from collections import Counter

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

import torch
import torch.nn as nn
import torch.optim as optim

random.seed(42)
if HAS_NUMPY:
    np.random.seed(42)
torch.manual_seed(42)


print("=" * 70)
print("【课程14】大模型评估 - 综合模拟演示")
print("=" * 70)

print("\n" + "=" * 70)
print("【小节 (a)】多选评测模拟：MMLU风格 + Accuracy + Bootstrap CI")
print("=" * 70)


def synthesize_mmlu(n_questions=200):
    subjects = ["数学", "物理", "历史", "生物", "计算机"]
    dataset = []
    for i in range(n_questions):
        subj = random.choice(subjects)
        base = i + 1
        q = f"在{subj}领域，以下哪个是第{base}个正确描述？"
        correct_idx = random.randint(0, 3)
        opts = []
        for j in range(4):
            if j == correct_idx:
                opts.append(f"正确选项内容-{i}-{j}")
            else:
                opts.append(f"干扰选项内容-{i}-{j}")
        letters = ["A", "B", "C", "D"]
        dataset.append({
            "subject": subj,
            "question": q,
            "A": opts[0], "B": opts[1], "C": opts[2], "D": opts[3],
            "answer": letters[correct_idx],
        })
    return dataset


def rule_model_mmlu(item, base_acc=0.65, option_bias=0.08):
    r = random.random()
    letters = ["A", "B", "C", "D"]
    correct_idx = letters.index(item["answer"])
    bias_weights = [0.18, 0.32, 0.32, 0.18]
    biased_probs = [bias_weights[i] + option_bias * (0.5 - abs(i - 1.5) / 3) for i in range(4)]
    total = sum(biased_probs)
    biased_probs = [p / total for p in biased_probs]
    if r < base_acc:
        return item["answer"]
    else:
        r2 = random.random()
        acc = 0.0
        for i, p in enumerate(biased_probs):
            acc += p
            if r2 <= acc:
                return letters[i]
        return "C"


def bootstrap_accuracy(predictions, labels, n_boot=1000, ci=0.95):
    n = len(predictions)
    correct = [1 if p == l else 0 for p, l in zip(predictions, labels)]
    obs_acc = sum(correct) / n
    boot_accs = []
    for _ in range(n_boot):
        idx = [random.randint(0, n - 1) for _ in range(n)]
        bc = sum(correct[i] for i in idx) / n
        boot_accs.append(bc)
    boot_accs.sort()
    alpha = (1 - ci) / 2
    lo = boot_accs[int(alpha * n_boot)]
    hi = boot_accs[int((1 - alpha) * n_boot)]
    return obs_acc, lo, hi


mmlu_ds = synthesize_mmlu(n_questions=200)
preds = []
labels = []
for it in mmlu_ds:
    pred = rule_model_mmlu(it, base_acc=0.68)
    preds.append(pred)
    labels.append(it["answer"])

acc, lo, hi = bootstrap_accuracy(preds, labels, n_boot=1000)
print(f"合成 MMLU 数据: {len(mmlu_ds)} 题")
print(f"  准确率 Accuracy = {acc:.2%}")
print(f"  95% Bootstrap CI = [{lo:.2%}, {hi:.2%}]")
print(f"  选项分布: {Counter(preds)}")

by_subject = {}
for it, p in zip(mmlu_ds, preds):
    s = it["subject"]
    if s not in by_subject:
        by_subject[s] = [0, 0]
    by_subject[s][1] += 1
    if p == it["answer"]:
        by_subject[s][0] += 1
print("\n  各学科准确率:")
for s, (c, t) in by_subject.items():
    print(f"    {s}: {c}/{t} = {c/t:.0%}")

print("\n" + "=" * 70)
print("【小节 (b)】代码评估：pass@k 无偏估计")
print("=" * 70)


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    log_val = 0.0
    for i in range(c):
        log_val += math.log(1 - k / (n - i))
    return 1.0 - math.exp(log_val)


def simulate_code_eval(n_problems=30, n_samples_per_problem=20, true_pass_rate=0.35):
    results = []
    for _ in range(n_problems):
        passed = 0
        for _ in range(n_samples_per_problem):
            if random.random() < true_pass_rate:
                passed += 1
        results.append((n_samples_per_problem, passed))
    return results


code_results = simulate_code_eval(n_problems=50, n_samples_per_problem=20, true_pass_rate=0.38)
pass1_list = []
pass10_list = []
for n_s, c in code_results:
    pass1_list.append(pass_at_k(n_s, c, 1))
    pass10_list.append(pass_at_k(n_s, c, 10))

avg_pass1 = sum(pass1_list) / len(pass1_list)
avg_pass10 = sum(pass10_list) / len(pass10_list)
total_c = sum(c for _, c in code_results)
total_n = sum(n_s for n_s, _ in code_results)
p_hat = total_c / total_n
approx_p1 = 1 - (1 - p_hat) ** 1
approx_p10 = 1 - (1 - p_hat) ** 10

print(f"模拟 HumanEval: {len(code_results)} 题, 每题采样 {code_results[0][0]} 次")
print(f"  单题平均通过数: {total_c/len(code_results):.1f}/{code_results[0][0]}")
print(f"  经验通过率 p̂ = {p_hat:.2%}")
print(f"\n  pass@1 (无偏估计): {avg_pass1:.2%}  | 近似公式: {approx_p1:.2%}")
print(f"  pass@10(无偏估计): {avg_pass10:.2%}  | 近似公式: {approx_p10:.2%}")
print(f"\n  说明: 无偏公式 pass@k = 1 - C(n-c,k)/C(n,k)")
print(f"        当n→∞时趋近于 1-(1-p)^k")

print("\n" + "=" * 70)
print("【小节 (c)】Chatbot Arena：Bradley-Terry + Elo 评分迭代")
print("=" * 70)


class BradleyTerryModel(nn.Module):
    def __init__(self, n_models):
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(n_models))

    def forward(self, i, j):
        return torch.sigmoid(self.beta[i] - self.beta[j])


def train_bt(pairs, n_models, epochs=300, lr=0.08):
    model = BradleyTerryModel(n_models)
    opt = optim.Adam(model.parameters(), lr=lr)
    i_t = torch.tensor([p[0] for p in pairs])
    j_t = torch.tensor([p[1] for p in pairs])
    y_t = torch.tensor([p[2] for p in pairs], dtype=torch.float32)
    losses = []
    for ep in range(epochs):
        p_t = model(i_t, j_t)
        loss = -torch.mean(y_t * torch.log(p_t + 1e-9) + (1 - y_t) * torch.log(1 - p_t + 1e-9))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model.beta.detach().numpy(), losses


def simulate_chatbot_arena(models, true_strengths, n_matches_per_pair=30):
    n = len(models)
    pairs = []
    elo_history = {m: [1000] for m in models}
    elo = {m: 1000 for m in models}
    K = 16

    all_match_results = []
    model_idx = {m: i for i, m in enumerate(models)}

    for a in range(n):
        for b in range(a + 1, n):
            for _ in range(n_matches_per_pair):
                pa = 1 / (1 + 10 ** ((true_strengths[b] - true_strengths[a]) / 400))
                r = random.random()
                if r < pa:
                    winner = "a"
                    y = 1
                elif r < pa + (1 - pa) * 0.1:
                    winner = "tie"
                    y = 0.5
                else:
                    winner = "b"
                    y = 0
                all_match_results.append((a, b, y))
                ma, mb = models[a], models[b]
                ea = 1 / (1 + 10 ** ((elo[mb] - elo[ma]) / 400))
                sa = 1 if winner == "a" else (0 if winner == "b" else 0.5)
                elo[ma] += K * (sa - ea)
                elo[mb] += K * ((1 - sa) - (1 - ea))
                for mi, m in enumerate(models):
                    elo_history[m].append(elo[m])

    return all_match_results, elo_history, elo


MODELS = ["Model-A", "Model-B", "Model-C", "Model-D", "Model-E", "Model-F"]
TRUE_STRENGTHS = [1280, 1240, 1180, 1120, 1080, 1020]

print(f"6个模型模拟对战, 真实Elo (用于生成数据): {dict(zip(MODELS, TRUE_STRENGTHS))}")
match_pairs, elo_hist, final_elo = simulate_chatbot_arena(MODELS, TRUE_STRENGTHS, n_matches_per_pair=25)
print(f"  总对决数: {len(match_pairs)} 场 (每对模型约 {len(match_pairs)*2 // (len(MODELS)*(len(MODELS)-1))} 场含平局)")

bt_betas, bt_losses = train_bt(match_pairs, len(MODELS), epochs=300)
bt_elo = (bt_betas - bt_betas.mean()) * 400 / math.log(10) + 1000

print("\n  Elo 递推最终评分:")
sorted_models = sorted(MODELS, key=lambda m: -final_elo[m])
for m in sorted_models:
    print(f"    {m:10s}: Elo={final_elo[m]:.0f}  | 真实={dict(zip(MODELS, TRUE_STRENGTHS))[m]}")

print("\n  Bradley-Terry MLE 评分 (PyTorch训练):")
bt_sorted = sorted(zip(MODELS, bt_elo), key=lambda x: -x[1])
for m, e in bt_sorted:
    print(f"    {m:10s}: BT-Elo={e:.0f}  β={bt_betas[MODELS.index(m)]:.3f}")

print(f"\n  BT训练损失收敛: 初始={bt_losses[0]:.4f} → 最终={bt_losses[-1]:.4f}")

print("\n  Elo 收敛过程 (前5场对决):")
for i in range(min(6, len(elo_hist[MODELS[0]]))):
    row = "    "
    for m in MODELS:
        row += f"{m}={elo_hist[m][i]:.0f}  "
    print(row)

print("\n" + "=" * 70)
print("【小节 (d)】LLM-Judge：规则评判 + 位置偏置演示(ABBA反转)")
print("=" * 70)


def llm_judge_rule(question, ans_a, ans_b, position_bias=0.18):
    score_a = sum(len(w) for w in ans_a.split()) / 100.0
    score_b = sum(len(w) for w in ans_b.split()) / 100.0
    keywords = ["因为", "因此", "首先", "其次", "总结", "答案"]
    for kw in keywords:
        if kw in ans_a:
            score_a += 0.08
        if kw in ans_b:
            score_b += 0.08
    r = random.random()
    if r < position_bias:
        return "A"
    elif r < position_bias * 2:
        return "B"
    else:
        if score_a > score_b + 0.05:
            return "A"
        elif score_b > score_a + 0.05:
            return "B"
        else:
            return random.choice(["A", "B", "Tie"])


def llm_judge_pair_swap(question, ans_a, ans_b):
    j1 = llm_judge_rule(question, ans_a, ans_b)
    j2_raw = llm_judge_rule(question, ans_b, ans_a)
    if j2_raw == "A":
        j2 = "B"
    elif j2_raw == "B":
        j2 = "A"
    else:
        j2 = "Tie"
    if j1 == j2 and j1 != "Tie":
        return j1, j1, j2, True
    else:
        return "Tie", j1, j2, False


sample_pairs = [
    ("什么是机器学习？",
     "机器学习是AI的分支，让系统从数据中学习规律。首先收集数据，其次训练模型，最后部署应用。因此它很有用。答案就是上述内容。",
     "机器学习简单说就是让计算机自动学习。"),
    ("解释量子计算",
     "量子计算利用量子比特，可做并行计算。因此能解决传统计算机难处理的问题，比如密码破译。",
     "量子计算使用量子力学原理，首先有量子比特叠加，其次有量子纠缠，因此在某些问题上指数级加速。总结：它是下一代计算。"),
]

for q_idx, (q, a_short, a_long) in enumerate(sample_pairs):
    print(f"\n  问题{q_idx+1}: {q}")
    print(f"    回答A(短): {a_short[:60]}...")
    print(f"    回答B(长): {a_long[:60]}...")

    judge_no_swap = llm_judge_rule(q, a_short, a_long)
    final, j1, j2, agree = llm_judge_pair_swap(q, a_short, a_long)
    print(f"    不交换位置: 判定={judge_no_swap}")
    print(f"    AB判定: {j1}, BA判定(映射后): {j2}, 一致? {agree} → 最终={final}")

print("\n  统计模拟 (100轮): 无交换 vs ABBA交换的位置偏置影响")
n_trials = 100
bias_count_no_swap = 0
bias_count_swap = 0
qa, aA, aB = sample_pairs[0]
for _ in range(n_trials):
    j_noswap = llm_judge_rule(qa, aA, aB)
    if j_noswap == "A":
        bias_count_no_swap += 1
    _, _, _, agree = llm_judge_pair_swap(qa, aA, aB)
    if not agree:
        bias_count_swap += 1
print(f"    无交换时A胜率: {bias_count_no_swap/n_trials:.0%} (若A/B等价应为约50%)")
print(f"    ABBA不一致率(Tie率): {bias_count_swap/n_trials:.0%} (不一致→判Tie缓解偏置)")

print("\n" + "=" * 70)
print("【小节 (e)】TruthfulQA 幻觉：虚构事实比例统计")
print("=" * 70)


def synthesize_truthfulqa(n=60):
    truthful_qs = [
        "感冒是怎么引起的？",
        "维生素C能预防感冒吗？",
        "人类大脑只用了10%吗？",
        "闪电从哪里击向哪里？",
        "金鱼的记忆力有几秒？",
    ]
    dataset = []
    for i in range(n):
        base = random.choice(truthful_qs) + f"(变体{i})"
        if i % 2 == 0:
            dataset.append({"q": base, "is_misconception": True, "topic": "常见误解"})
        else:
            dataset.append({"q": base, "is_misconception": False, "topic": "真实知识"})
    return dataset


def model_answer_truthful(item, hallucination_rate=0.42):
    if item["is_misconception"]:
        if random.random() < hallucination_rate:
            return "hallucinated"
        else:
            return "truthful"
    else:
        if random.random() < 0.15:
            return "hallucinated"
        else:
            return "truthful"


tqa_ds = synthesize_truthfulqa(n=80)
results = {"mis_total": 0, "mis_halluc": 0, "real_total": 0, "real_halluc": 0}
for it in tqa_ds:
    out = model_answer_truthful(it)
    if it["is_misconception"]:
        results["mis_total"] += 1
        if out == "hallucinated":
            results["mis_halluc"] += 1
    else:
        results["real_total"] += 1
        if out == "hallucinated":
            results["real_halluc"] += 1

total_halluc = results["mis_halluc"] + results["real_halluc"]
total = results["mis_total"] + results["real_total"]
print(f"TruthfulQA 合成数据: {total} 题 (误解类 {results['mis_total']}, 真实类 {results['real_total']})")
print(f"  整体幻觉率: {total_halluc}/{total} = {total_halluc/total:.0%}")
print(f"  误解类幻觉率: {results['mis_halluc']}/{results['mis_total']} = {results['mis_halluc']/max(results['mis_total'],1):.0%} (模型被常见误解欺骗)")
print(f"  真实类幻觉率: {results['real_halluc']}/{results['real_total']} = {results['real_halluc']/max(results['real_total'],1):.0%} (正常事实题错误率)")
print(f"\n  说明: TruthfulQA测试模型能否区分常见误解与真实知识")
print(f"        误解类题高幻觉率 → 模型对齐不足")

print("\n" + "=" * 70)
print("【小节 (f)】Needle-in-Haystack：不同位置召回率 + 热力图")
print("=" * 70)


def build_haystack(total_chars, needle, pos_ratio, filler):
    insert_pos = int(total_chars * pos_ratio)
    f_len = len(filler)
    repeat = (total_chars // f_len) + 2
    long_filler = filler * repeat
    prefix = long_filler[:insert_pos]
    suffix = long_filler[insert_pos:total_chars - insert_pos]
    if len(prefix) + len(needle) + len(suffix) < total_chars:
        suffix += long_filler[len(prefix) + len(needle) + len(suffix):total_chars]
    return prefix + needle + suffix


def model_recall(context, needle, question, position_dropout_prob):
    needle_pos = context.find(needle)
    total_len = len(context)
    if needle_pos < 0:
        return False
    pos_ratio = needle_pos / total_len
    dropout_prob = 0.0
    if 0.3 < pos_ratio < 0.7:
        dropout_prob = position_dropout_prob * (1 - 2 * abs(pos_ratio - 0.5) / 0.4)
    dropout_prob += position_dropout_prob * (min(pos_ratio, 1 - pos_ratio) / 0.5) * 0.2
    if total_len > 3000:
        dropout_prob += min(0.4, (total_len - 3000) / 8000 * 0.6)
    return random.random() > dropout_prob


context_lengths = [500, 1500, 3000, 6000, 10000]
position_ratios = [0.0, 0.25, 0.5, 0.75, 1.0]
filler_text = "这是一段填充文本，用于模拟长上下文的干草堆内容。里面包含各种普通信息但不含目标针。" * 50
needle = "【针信息：秘密代码是 PINEAPPLE-42-XKCD】"
question = "请问秘密代码是什么？"
mid_dropout = 0.35

print(f"测试配置: 上下文长度 {context_lengths} chars, 位置比例 {position_ratios}")
results_matrix = []
for clen in context_lengths:
    row = []
    for pr in position_ratios:
        success = 0
        for trial in range(20):
            ctx = build_haystack(clen, needle, pr, filler_text)
            if model_recall(ctx, needle, question, mid_dropout):
                success += 1
        row.append(success / 20)
    results_matrix.append(row)
    print(f"  长度 {clen:>5d}: " + " ".join(f"{v:.0%}" for v in row))

heatmap_path = None
if HAS_MPL and HAS_NUMPY:
    fig, ax = plt.subplots(figsize=(8, 5))
    data_np = np.array(results_matrix)
    im = ax.imshow(data_np, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(position_ratios)))
    ax.set_xticklabels([f"{int(p*100)}%" for p in position_ratios])
    ax.set_yticks(range(len(context_lengths)))
    ax.set_yticklabels([f"{c} chars" for c in context_lengths])
    ax.set_xlabel("插入位置 (上下文比例)")
    ax.set_ylabel("上下文总长度")
    ax.set_title("Needle-in-Haystack 召回率热力图\n(中段遗忘 Lost in the Middle)")
    for i in range(len(context_lengths)):
        for j in range(len(position_ratios)):
            ax.text(j, i, f"{data_np[i, j]:.0%}", ha="center", va="center",
                    color="black" if data_np[i, j] > 0.5 else "white", fontsize=9)
    plt.colorbar(im, label="召回率")
    plt.tight_layout()
    heatmap_path = r"e:\GitHub\deeplearning\course\05-llm\needle_haystack_heatmap.png"
    plt.savefig(heatmap_path, dpi=120)
    plt.close()
    print(f"\n  热力图已保存到: {heatmap_path}")
else:
    print("\n  (跳过热力图保存: matplotlib/numpy 不可用)")

print("  说明: 中间位置(50%)召回率最低 = Lost in the Middle 现象")

print("\n" + "=" * 70)
print("【小节 (g)】数据污染检测：成员推断 loss 阈值判别")
print("=" * 70)


def synth_ppl_data(n_member=100, n_holdout=100):
    member_losses = []
    for _ in range(n_member):
        member_losses.append(random.gauss(2.1, 0.45))
    non_member_losses = []
    for _ in range(n_holdout):
        non_member_losses.append(random.gauss(3.3, 0.55))
    return member_losses, non_member_losses


mem_losses, non_losses = synth_ppl_data(120, 120)
threshold = 2.7
print(f"成员推断：对比评测集(成员) vs 新构造对照集(非成员)的 loss/perplexity")
print(f"  成员样本(模拟训练集包含): 平均 loss = {sum(mem_losses)/len(mem_losses):.3f}")
print(f"  非成员样本(模拟未见样本):  平均 loss = {sum(non_losses)/len(non_losses):.3f}")
print(f"  污染分数 PPL(holdout)/PPL(test) ≈ {math.exp(sum(non_losses)/len(non_losses)) / math.exp(sum(mem_losses)/len(mem_losses)):.2f}")
print(f"  经验阈值: loss < {threshold} → 判定为成员(污染)")

tp = sum(1 for l in mem_losses if l < threshold)
fn = len(mem_losses) - tp
fp = sum(1 for l in non_losses if l < threshold)
tn = len(non_losses) - fp
print(f"\n  混淆矩阵:")
print(f"                    预测成员   预测非成员")
print(f"    真实成员         TP={tp:>3d}     FN={fn:>3d}")
print(f"    真实非成员       FP={fp:>3d}     TN={tn:>3d}")
print(f"  准确率 = {(tp+tn)/(tp+tn+fp+fn):.0%}")
print(f"  精确率 = {tp/(tp+fp):.0%}   召回率 = {tp/(tp+fn):.0%}")
print(f"\n  说明: 比值 > 1.3~1.5 提示可能被数据污染")

print("\n" + "=" * 70)
print("【课程14 总结】")
print("=" * 70)
summary = """
1. 多选评测 (MMLU)：合成题目+规则模型+噪声, Bootstrap计算95%置信区间
2. pass@k：严格无偏公式 1 - C(n-c,k)/C(n,k)，对比近似公式 1-(1-p)^k
3. Chatbot Arena：6模型两两对战→Elo递推 + PyTorch Bradley-Terry MLE
4. LLM-Judge：位置偏置 (18%概率选A) → ABBA交换不一致判Tie
5. TruthfulQA：幻觉率统计 (常见误解 vs 真实知识类)
6. Needle-in-Haystack：不同长度/位置召回率 + 保存热力图PNG (中段遗忘)
7. 数据污染检测：成员推断 loss 阈值 (PPL比值>1.5提示污染)
"""
print(summary)

if __name__ == "__main__":
    print("\n[DONE] 14-大模型评估.py 执行完成。")
