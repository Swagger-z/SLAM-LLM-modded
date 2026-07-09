import re
from collections import defaultdict

def parse_metrics(file_path):
    callhome_metrics = defaultdict(int)
    swbd_metrics = defaultdict(int)
    callhome_count = 0
    swbd_count = 0

    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for line in lines:
            # 查找包含 'en_' 或 'sw_' 的行
            if '|' in line and ('en_' in line or 'sw_' in line):
                # print(line, flush=True)
                # 分割行并清理空白字符
                parts = [p.strip() for p in line.replace('|','').split(' ') if p.strip()]
                # print(parts, flush=True)
                if len(parts) >= 8:  # 确保有足够的列
                    spkr = parts[0]
                    try:
                        metrics = {
                            'snt': int(parts[1]),
                            'chr': int(parts[2]),
                            'corr': int(parts[3]),
                            'sub': int(parts[4]),
                            'del': int(parts[5]),
                            'ins': int(parts[6]),
                            'err': int(parts[7]),
                            's_err': int(parts[8]) if len(parts) > 8 else 0
                        }
                        
                        if spkr.startswith('en_'):
                            callhome_count += 1
                            for key, value in metrics.items():
                                callhome_metrics[key] += value
                        elif spkr.startswith('sw_'):
                            swbd_count += 1
                            for key, value in metrics.items():
                                swbd_metrics[key] += value
                    except ValueError as e:
                        print(f"Error parsing line: {line}")
                        print(f"Error: {e}")
                        continue

    # 计算平均值
    callhome_avg = {k: v/callhome_count if callhome_count > 0 else 0 
                    for k, v in callhome_metrics.items()}
    swbd_avg = {k: v/swbd_count if swbd_count > 0 else 0 
                for k, v in swbd_metrics.items()}

    return {
        'callhome': {
            'total': callhome_metrics,
            'avg': callhome_avg,
            'count': callhome_count
        },
        'swbd': {
            'total': swbd_metrics,
            'avg': swbd_avg,
            'count': swbd_count
        }
    }

def print_metrics(results):
    for subset in ['callhome', 'swbd']:
        print(f"\n{subset.upper()} Metrics:")
        print(f"Number of speakers: {results[subset]['count']}")
        print("\nTotal:")
        for key, value in results[subset]['total'].items():
            print(f"{key}: {value}")
        print(f"metric for subset {subset}:")
        corr_rate = results[subset]['total']['corr'] / results[subset]['total']['chr'] * 100
        sub_rate = results[subset]['total']['sub'] / results[subset]['total']['chr'] * 100
        del_rate = results[subset]['total']['del'] / results[subset]['total']['chr'] * 100
        ins_rate = results[subset]['total']['ins'] / results[subset]['total']['chr'] * 100
        err_rate = results[subset]['total']['err'] / results[subset]['total']['chr'] * 100

        print(f"corr_rate: {corr_rate:.2f}, sub_rate: {sub_rate:.2f}, del_rate: {del_rate:.2f}, ins_rate: {ins_rate:.2f}, err_rate: {err_rate:.2f}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('input_file', help='输入文件路径')
    args = parser.parse_args()

    results = parse_metrics(args.input_file)
    print_metrics(results)