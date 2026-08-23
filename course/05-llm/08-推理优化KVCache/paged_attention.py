import torch


class PagedAttention:
    def __init__(self, num_seqs: int, num_heads: int, head_dim: int,
                 page_size: int = 16, max_pages: int = 64):
        self.page_size = page_size
        self.max_pages = max_pages
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.pages = torch.zeros(max_pages, 2, num_heads, page_size, head_dim)
        self.free_pages = list(range(max_pages))
        self.seq_pages = {i: [] for i in range(num_seqs)}
        self.seq_lens = {i: 0 for i in range(num_seqs)}

    def allocate_page(self, seq_id: int) -> int:
        if not self.free_pages:
            return -1
        page_id = self.free_pages.pop(0)
        self.seq_pages[seq_id].append(page_id)
        return page_id

    def append(self, seq_id: int, k: torch.Tensor, v: torch.Tensor):
        for i in range(k.shape[2]):
            if self.seq_lens[seq_id] % self.page_size == 0:
                self.allocate_page(seq_id)
            page_idx = self.seq_lens[seq_id] // self.page_size
            offset = self.seq_lens[seq_id] % self.page_size
            if page_idx < len(self.seq_pages[seq_id]):
                pg = self.seq_pages[seq_id][page_idx]
                self.pages[pg, 0, :, offset, :] = k[0, :, i, :]
                self.pages[pg, 1, :, offset, :] = v[0, :, i, :]
            self.seq_lens[seq_id] += 1

    def get(self, seq_id: int) -> tuple:
        pages = self.seq_pages[seq_id]
        k_list, v_list = [], []
        for pg in pages:
            k_list.append(self.pages[pg, 0])
            v_list.append(self.pages[pg, 1])
        if k_list:
            return torch.cat(k_list, dim=1), torch.cat(v_list, dim=1)
        return torch.zeros(1, self.num_heads, 0, self.head_dim), torch.zeros(1, self.num_heads, 0, self.head_dim)


def run_paged_attention():
    print("=" * 60)
    print("PagedAttention 演示")
    print("=" * 60)

    pa = PagedAttention(2, 4, 64, page_size=4, max_pages=16)
    for seq_id in range(2):
        for step in range(6):
            k = torch.randn(1, 4, 1, 64)
            v = torch.randn(1, 4, 1, 64)
            pa.append(seq_id, k, v)

    for seq_id in range(2):
        k, v = pa.get(seq_id)
        print(f"  Seq {seq_id}: k_shape={k.shape}, pages={len(pa.seq_pages[seq_id])}")

    print("\nPagedAttention: 页式管理，减少显存碎片")


if __name__ == "__main__":
    run_paged_attention()