import torch


def rule_based_generate(prompt, max_len=20):
    responses = {
        "GPT": "GPT系列模型由OpenAI开发，最新版本为GPT-4。",
        "BERT": "BERT是Google开发的双向编码器模型，擅长理解任务。",
        "Transformer": "Transformer架构由Vaswani等人于2017年提出，是现代NLP的基础。",
        "发布": "大语言模型的发布时间对于了解其发展历程很有帮助。",
    }
    response = ""
    for key, value in responses.items():
        if key in prompt:
            response = value
            break
    if not response:
        response = f"关于'{prompt[:10]}'的信息，参考文档中可能有相关内容。"
    return response


if __name__ == "__main__":
    print("=== 生成组件演示 ===")
    test_prompts = [
        "GPT-4是哪一年发布的？",
        "BERT是谁开发的？",
        "Transformer的核心是什么？",
        "今天天气怎么样？",
    ]
    for prompt in test_prompts:
        response = rule_based_generate(prompt)
        print(f"  问题: {prompt}")
        print(f"  回答: {response}")
        print()