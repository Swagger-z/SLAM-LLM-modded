import argparse
import evaluate
import json
# from evaluate import load

def sort_refs_and_hyps(refs, hyps):
    # 创建字典存储ref和hyp的id到行的映射
    ref_dict = {line.split()[0]: line for line in refs}
    hyp_dict = {line.split()[0]: line for line in hyps}
    # 修改打印语句以显示字典的前五个键值对
    # print(f"ref_dict example: {dict(list(ref_dict.items())[:5])}")
    # print(f"hyp_dict example: {dict(list(hyp_dict.items())[:5])}")
    # 按照refs中的id顺序重新排列hyps
    sorted_refs = []
    sorted_hyps = []
    for ref_line in refs:
        ref_id = ref_line.split()[0]
        sorted_refs.append(ref_line)
        if ref_id in hyp_dict:
            sorted_hyps.append(hyp_dict[ref_id])
        else:
            print(f"警告: 在hyps中未找到ID {ref_id}")
            sorted_hyps.append(ref_line)  # 如果找不到对应的hyp,使用ref作为替代
    return sorted_refs, sorted_hyps


def main(args):
    bertscore = evaluate.load("bertscore")
    with open(args.ref_file, "r") as f:
        ref_lines = f.readlines()
    with open(args.hyp_file, "r") as f:
        hyp_lines = f.readlines()
    refs, hyps = sort_refs_and_hyps(ref_lines, hyp_lines)
    # 提取文本部分并用双引号包裹
    refs = [" ".join(line.strip().split()[1:]) for line in refs]  # 去掉ID，只保留文本
    hyps = [" ".join(line.strip().split()[1:]) for line in hyps]
    print(f"refs example: {refs[0:5]}")
    print(f"hyps example: {hyps[0:5]}")
    scores = bertscore.compute(predictions=hyps[:5], references=refs[:5], lang="en")
    print(scores)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref_file", type=str, required=True)
    parser.add_argument("--hyp_file", type=str, required=True)
    args = parser.parse_args()
    main(args)

