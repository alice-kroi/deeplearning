import numpy as np


def bayes_theorem(prior, likelihood, evidence):
    return (likelihood * prior) / evidence


def total_probability(likelihoods, priors):
    likelihoods = np.asarray(likelihoods)
    priors = np.asarray(priors)
    return np.sum(likelihoods * priors)


def naive_bayes_classify(priors, likelihoods, evidence):
    posteriors = {}
    for cls in priors:
        posteriors[cls] = bayes_theorem(priors[cls], likelihoods[cls], evidence)
    return posteriors


def medical_test_example():
    print("=" * 50)
    print("贝叶斯公式演示 - 医学检验案例")
    print("=" * 50)

    P_D = 0.01
    P_T_given_D = 0.99
    P_T_given_notD = 0.05

    print(f"\n疾病发病率: P(D) = {P_D}")
    print(f"检测灵敏度: P(T|D) = {P_T_given_D}")
    print(f"误诊率: P(T|¬D) = {P_T_given_notD}")

    P_notD = 1 - P_D
    P_T = total_probability(
        [P_T_given_D, P_T_given_notD],
        [P_D, P_notD]
    )
    print(f"\n全概率公式: P(T) = P(T|D)P(D) + P(T|¬D)P(¬D)")
    print(f"  P(T) = {P_T_given_D}×{P_D} + {P_T_given_notD}×{P_notD} = {P_T:.4f}")

    P_D_given_T = bayes_theorem(P_D, P_T_given_D, P_T)
    print(f"\n贝叶斯公式: P(D|T) = P(T|D)P(D) / P(T)")
    print(f"  P(D|T) = {P_T_given_D}×{P_D} / {P_T:.4f} = {P_D_given_T:.4f}")

    print(f"\n关键洞察:")
    print(f"  即使检测灵敏度高达 99%")
    print(f"  阳性预测值仅为 {P_D_given_T:.2%}")
    print(f"  因为基础率很低 (1%), 大部分阳性是误诊!")

    print(f"\n这就是'基础率忽视'谬误")
    print(f"  看到阳性结果就高估患病概率")
    print(f"  必须用贝叶斯把先验考虑进去")


def spam_filter_example():
    print("\n" + "=" * 50)
    print("贝叶斯公式演示 - 垃圾邮件过滤")
    print("=" * 50)

    P_spam = 0.3
    P_ham = 0.7
    P_word_given_spam = 0.8
    P_word_given_ham = 0.1

    print(f"\n先验: P(垃圾) = {P_spam}, P(正常) = {P_ham}")
    print(f"似然: P('免费'|垃圾) = {P_word_given_spam}")
    print(f"      P('免费'|正常) = {P_word_given_ham}")

    P_word = total_probability(
        [P_word_given_spam, P_word_given_ham],
        [P_spam, P_ham]
    )
    P_spam_given_word = bayes_theorem(P_spam, P_word_given_spam, P_word)
    print(f"\n证据: P('免费') = {P_word:.4f}")
    print(f"后验: P(垃圾|'免费') = {P_spam_given_word:.4f}")

    print(f"\n含义: 看到'免费'这个词后, 垃圾邮件概率从 {P_spam} 升到 {P_spam_given_word:.2%}")


if __name__ == "__main__":
    medical_test_example()
    spam_filter_example()