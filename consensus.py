"""用六个原始视图的邻居决定从哪个分量生成正例。这里不读类别标签。"""
import torch


@torch.no_grad()
def view_neighbors(views, k):
    """输入已按列 min-max 归一化。固定编号顺序处理等距邻居。"""
    if len(views) != 6 or not 0 < k < len(views[0]):
        raise ValueError("需要六个视图，且 0 < k < 样本数")
    indices = []
    for view in views:
        distances = torch.cdist(view.cpu(), view.cpu())
        distances.fill_diagonal_(torch.inf)
        indices.append(distances.argsort(dim=1, stable=True)[:, :k].clone())
    return torch.stack(indices, dim=1).to(views[0].device)


@torch.no_grad()
def vote(probabilities, indices):
    """每个视图先平均 K 个邻居的轮初解析概率，再投一票。-1 表示无多数。"""
    if indices.shape[1] != 6:
        raise ValueError("四票规则仅适用于六视图")
    choices = probabilities[indices].mean(dim=2).argmax(dim=-1)
    counts = probabilities.new_zeros(probabilities.shape)
    counts.scatter_add_(1, choices, torch.ones_like(choices, dtype=counts.dtype))
    support, target = counts.max(dim=1)
    return target.masked_fill(support < 4, -1)


@torch.no_grad()
def choose_source(owner, suggestions):
    """未达四票时保留本批实时预测。仅改变构对，不改 VaDE 的责任概率。"""
    return torch.where(suggestions >= 0, suggestions, owner)
