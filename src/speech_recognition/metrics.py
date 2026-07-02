from jiwer import cer, wer


def compute_wer(reference: str, hypothesis: str) -> float:
    """计算词错误率；空参考文本按零错误处理。"""

    if not reference.strip():
        return 0.0
    return wer(reference, hypothesis)


def compute_cer(reference: str, hypothesis: str) -> float:
    """计算字符错误率；空参考文本按零错误处理。"""

    if not reference.strip():
        return 0.0
    return cer(reference, hypothesis)


def evaluate_results(results: list) -> dict:
    """汇总识别结果，输出中文CER、英文WER和平均错误率。"""

    report = {}
    grouped = {"zh": {"refs": [], "hyps": []}, "en": {"refs": [], "hyps": []}}
    for item in results:
        lang = item["language"]
        if lang not in grouped:
            continue
        grouped[lang]["refs"].append(item["reference"])
        grouped[lang]["hyps"].append(item["hypothesis"])

    metrics_for_average = []
    for lang, data in grouped.items():
        count = len(data["refs"])
        if count == 0:
            report[lang] = {"CER" if lang == "zh" else "WER": 0.0, "count": 0}
            continue
        if lang == "zh":
            # 中文按字符评价，避免额外分词策略影响指标。
            score = compute_cer("".join(data["refs"]), "".join(data["hyps"]))
            report[lang] = {"CER": round(score * 100, 2), "count": count}
            metrics_for_average.append(report[lang]["CER"])
        else:
            # 英文保留天然空格分词，使用词错误率评价。
            score = compute_wer(" ".join(data["refs"]), " ".join(data["hyps"]))
            report[lang] = {"WER": round(score * 100, 2), "count": count}
            metrics_for_average.append(report[lang]["WER"])

    report["overall_avg"] = round(sum(metrics_for_average) / len(metrics_for_average), 2) if metrics_for_average else 0.0
    return report
