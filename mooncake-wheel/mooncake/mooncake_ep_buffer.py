import os
import warnings

import torch
import torch.distributed as dist
from typing import Any, Callable, List, Tuple, Optional, Union


class EventOverlap:
    """
    A wrapper class to manage CUDA events, also for better overlapping convenience.

    Attributes:
        event: the CUDA event captured.
        extra_tensors: an easier way to simulate PyTorch tensor `record_stream`, may be useful with CUDA graph.
    """

    def __init__(
        self,
        event: Optional["ep.EventHandle"] = None,
        extra_tensors: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> None:
        """
        Initialize the class.

        Arguments:
            event: the CUDA event captured.
            extra_tensors: an easier way to simulate PyTorch tensor `record_stream`, may be useful with CUDA graph.
        """
        self.event = event

        # NOTES: we use extra tensors to achieve stream recording, otherwise,
        # stream recording will be incompatible with CUDA graph.
        self.extra_tensors = extra_tensors

    def current_stream_wait(self) -> None:
        """
        The current stream `torch.cuda.current_stream()` waits for the event to be finished.
        """
        assert self.event is not None
        self.event.current_stream_wait()

    def __enter__(self) -> Any:
        """
        Utility for overlapping and Python `with` syntax.

        You can overlap the kernels on the current stream with the following example:
        ```python
        event_overlap = event_after_all_to_all_kernels()
        with event_overlap():
            do_something_on_current_stream()
        # After exiting the `with` scope, the current stream with wait the event to be finished.
        ```
        """
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """
        Utility for overlapping and Python `with` syntax.

        Please follow the example in the `__enter__` function.
        """
        if self.event is not None:
            self.event.current_stream_wait()


class Buffer:
    def __init__(self, group: dist.ProcessGroup, num_ep_buffer_bytes: int = 0):
        from mooncake import ep, pg

        # Initialize the CPP runtime
        self.rank = group.rank()
        self.group_size = group.size()
        self.group = group
        self.num_ep_buffer_bytes = num_ep_buffer_bytes
        self.backend = self._resolve_mooncake_backend()
        self.runtime = None
        # Fallback flag and buffers.
        # Note: `sync_nvlink_ipc_handles()` can mutate C++ `ibgda_disabled_` (True->False when
        # P2P+IPC succeeds for all ranks). We re-evaluate after IPC sync below.
        self._use_fallback = False
        self._fallback_next_combine_buffer: Optional[torch.Tensor] = None

        force_fallback = os.environ.get("MOONCAKE_EP_FORCE_FALLBACK", "").lower()
        if force_fallback in {"1", "true", "yes", "on"}:
            self._use_fallback = True
            return

        try:
            # Get the index of the closest NIC.
            preferred_hca = self._get_preferred_hca()
            self.runtime = ep.Buffer(
                self.rank, self.group_size, num_ep_buffer_bytes, preferred_hca
            )
            self._use_fallback = bool(self.runtime.ibgda_disabled())
            self.connect()
        except Exception as exc:
            warnings.warn(
                "Mooncake EP fast path is unavailable; using Python fallback. "
                f"Reason: {type(exc).__name__}: {exc}",
                RuntimeWarning,
            )
            self.runtime = None
            self._use_fallback = True

    def _resolve_mooncake_backend(self):
        if hasattr(self.group, "_get_backend"):
            try:
                return self.group._get_backend(torch.device("cuda"))
            except Exception:
                pass
        return self.group

    def _backend_candidates(self):
        yield self.group
        if self.backend is not self.group:
            yield self.backend

    def _call_with_backend_candidates(self, fn, *args):
        last_exc = None
        for backend in self._backend_candidates():
            try:
                return fn(backend, *args)
            except Exception as exc:
                last_exc = exc
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No Mooncake backend candidate is available.")

    def _get_preferred_hca(self):
        from mooncake import pg

        return self._call_with_backend_candidates(
            pg.get_preferred_hca, f"cuda:{torch.cuda.current_device()}"
        )

    def _get_active_ranks(self):
        from mooncake.ep import get_active_ranks

        return self._call_with_backend_candidates(get_active_ranks)

    def _effective_active_ranks(self, active_ranks: Optional[torch.Tensor], device: torch.device):
        """Combine caller-provided ElasticEP mask with Mooncake backend liveness."""
        backend_active = self._get_active_ranks().to(device=device, dtype=torch.int32)
        if active_ranks is None or active_ranks.numel() != backend_active.numel():
            return backend_active
        caller_active = active_ranks.to(device=device, dtype=torch.int32)
        return ((caller_active != 0) & (backend_active != 0)).to(torch.int32)
    
    def connect(self, is_update: bool = False):
        from mooncake import ep

        if self.runtime is None:
            self._use_fallback = True
            return

        if not self._use_fallback:
            (raddr, rkey) = self.runtime.get_mr_info()

            raddr = torch.tensor([raddr], dtype=torch.int64, device="cuda")
            raddrs = [
                torch.empty(1, dtype=torch.int64, device="cuda")
                for _ in range(self.group_size)
            ]
            dist.all_gather(raddrs, raddr, self.group)
            raddrs = torch.cat(raddrs).tolist()

            rkey = torch.tensor([rkey], dtype=torch.int32, device="cuda")
            rkeys = [
                torch.empty(1, dtype=torch.int32, device="cuda")
                for _ in range(self.group_size)
            ]
            dist.all_gather(rkeys, rkey, self.group)
            rkeys = torch.cat(rkeys).tolist()

            all_to_all_size = ep.MAX_QP_COUNT // self.group_size

            if is_update:
                self.runtime.update_local_qpns()

            local_qpns = self.runtime.get_local_qpns()
            local_qpns = list(
                torch.unbind(
                    torch.tensor(local_qpns, dtype=torch.int32, device="cuda").view(
                        -1, all_to_all_size
                    )
                )
            )
            remote_qpns = [
                torch.empty(all_to_all_size, dtype=torch.int32, device="cuda")
                for _ in range(self.group_size)
            ]
            dist.all_to_all(remote_qpns, local_qpns, self.group)
            remote_qpns = torch.cat(remote_qpns).tolist()

            if self.runtime.is_roce():
                (subnet_prefix, interface_id) = self.runtime.get_gid()

                subnet_prefix = torch.tensor(
                    [subnet_prefix], dtype=torch.int64, device="cuda"
                )
                subnet_prefixes = [
                    torch.empty(1, dtype=torch.int64, device="cuda")
                    for _ in range(self.group_size)
                ]
                dist.all_gather(subnet_prefixes, subnet_prefix, self.group)
                subnet_prefixes = torch.cat(subnet_prefixes).tolist()

                interface_id = torch.tensor(
                    [interface_id], dtype=torch.int64, device="cuda"
                )
                interface_ids = [
                    torch.empty(1, dtype=torch.int64, device="cuda")
                    for _ in range(self.group_size)
                ]
                dist.all_gather(interface_ids, interface_id, self.group)
                interface_ids = torch.cat(interface_ids).tolist()

                from mooncake.ep import get_active_ranks
                active_ranks_mask = self._get_active_ranks().tolist()
                self.runtime.sync_roce(
                    raddrs, rkeys, remote_qpns, subnet_prefixes, interface_ids,
                    active_ranks_mask
                )
            else:
                local_lids = self.runtime.get_local_lids()
                local_lids = list(
                    torch.unbind(
                        torch.tensor(local_lids, dtype=torch.int32, device="cuda").view(
                            -1, all_to_all_size
                        )
                    )
                )
                remote_lids = [
                    torch.empty(all_to_all_size, dtype=torch.int32, device="cuda")
                    for _ in range(self.group_size)
                ]
                dist.all_to_all(remote_lids, local_lids, self.group)
                remote_lids = torch.cat(remote_lids).tolist()

                from mooncake.ep import get_active_ranks
                active_ranks_mask = self._get_active_ranks().tolist()
                self.runtime.sync_ib(raddrs, rkeys, remote_qpns, remote_lids,
                                     active_ranks_mask)

        try:
            local_handle_ints = self.runtime.get_ipc_handle()
            # pybind11 converts std::vector<int32_t> to a list of integers
            local_handle_tensor = torch.tensor(
                local_handle_ints, dtype=torch.int32, device="cuda"
            )
            handles = [
                torch.empty(len(local_handle_ints), dtype=torch.int32, device="cuda")
                for _ in range(self.group_size)
            ]
            dist.all_gather(handles, local_handle_tensor, self.group)
            remote_handles = [h.tolist() for h in handles]
            from mooncake.ep import get_active_ranks
            active_ranks_mask = self._get_active_ranks().tolist()
            self.runtime.sync_nvlink_ipc_handles(remote_handles,
                                                 active_ranks_mask)
        except Exception as e:
            import warnings

            warnings.warn(
                f"[Rank {self.rank}] Failed to exchange IPC handles: {e}. Falling back.",
                RuntimeWarning,
                stacklevel=2,
            )

        use_fast_path = False
        try:
            use_fast_path = bool(self.runtime.use_fast_path())
        except Exception:
            ibgda_disabled = bool(self.runtime.ibgda_disabled())
            use_fast_path = not ibgda_disabled

        self._use_fallback = not use_fast_path


    def update_ep_member(self):
        self.connect(True)

    @staticmethod
    def get_ep_buffer_size_hint(
        num_max_dispatch_tokens_per_rank: int,
        hidden: int,
        num_ranks: int,
        num_experts: int,
    ) -> int:
        from mooncake.ep import get_ep_buffer_size_hint

        return get_ep_buffer_size_hint(
            num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts
        )

    # noinspection PyTypeChecker
    def dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        active_ranks: torch.Tensor,
        num_max_dispatch_tokens_per_rank: int,
        num_experts: int,
        timeout_us: int,
        use_fp8: bool = True,
        async_finish: bool = False,
        return_recv_hook: bool = False,
    ) -> Tuple[
        Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor],
        torch.Tensor,
        Tuple,
        EventOverlap,
        Callable,
    ]:
        if self._use_fallback:
            from mooncake.ep import get_active_ranks

            (
                packed_recv_x,
                packed_recv_x_scales,
                packed_recv_count,
                packed_recv_src_info,
                packed_recv_layout_range,
                event,
                hook,
            ) = self._fallback_dispatch(
                x,
                topk_idx,
                active_ranks,
                num_max_dispatch_tokens_per_rank,
                num_experts,
                use_fp8,
                return_recv_hook,
            )
            effective_active_ranks = self._effective_active_ranks(active_ranks, active_ranks.device).to(
                device=active_ranks.device, dtype=active_ranks.dtype
            )
            if active_ranks.numel() == effective_active_ranks.numel():
                active_ranks.copy_(effective_active_ranks)
        else:
            (
                packed_recv_x,
                packed_recv_x_scales,
                packed_recv_count,
                packed_recv_src_info,
                packed_recv_layout_range,
                event,
                hook,
            ) = self.runtime.dispatch(
                x,
                topk_idx,
                active_ranks,
                num_max_dispatch_tokens_per_rank,
                num_experts,
                timeout_us,
                use_fp8,
                async_finish,
                return_recv_hook,
            )
        handle = (
            packed_recv_src_info,
            packed_recv_layout_range,
            num_max_dispatch_tokens_per_rank,
            x.size(1),
            num_experts,
        )
        tensors_to_record = (
            x,
            topk_idx,
            packed_recv_x,
            packed_recv_x_scales,
            packed_recv_count,
            packed_recv_src_info,
            packed_recv_layout_range,
        )
        return (
            (packed_recv_x, packed_recv_x_scales) if use_fp8 else packed_recv_x,
            packed_recv_count,
            handle,
            EventOverlap(event, tensors_to_record if async_finish else None),
            hook,
        )

    # noinspection PyTypeChecker
    def combine(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        active_ranks: torch.Tensor,
        timeout_us: int,
        handle: tuple,
        zero_copy: bool = False,
        async_finish: bool = False,
        return_recv_hook: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, EventOverlap, Callable]:
        (
            src_info,
            layout_range,
            num_max_dispatch_tokens_per_rank,
            hidden,
            num_experts,
        ) = handle
        if self._use_fallback:
            from mooncake.ep import get_active_ranks

            combined_x, event, hook = self._fallback_combine(
                x,
                topk_idx,
                topk_weights,
                active_ranks,
                src_info,
                layout_range,
                num_max_dispatch_tokens_per_rank,
                num_experts,
                zero_copy,
                return_recv_hook,
                out,
            )
            effective_active_ranks = self._effective_active_ranks(active_ranks, active_ranks.device).to(
                device=active_ranks.device, dtype=active_ranks.dtype
            )
            if active_ranks.numel() == effective_active_ranks.numel():
                active_ranks.copy_(effective_active_ranks)
        else:
            combined_x, event, hook = self.runtime.combine(
                x,
                topk_idx,
                topk_weights,
                src_info,
                layout_range,
                active_ranks,
                num_max_dispatch_tokens_per_rank,
                num_experts,
                timeout_us,
                zero_copy,
                async_finish,
                return_recv_hook,
                out,
            )
        tensors_to_record = (
            x,
            topk_idx,
            topk_weights,
            src_info,
            layout_range,
            combined_x,
        )
        return (
            combined_x,
            EventOverlap(event, tensors_to_record if async_finish else None),
            hook,
        )

    def get_next_combine_buffer(self, handle: object):
        (
            src_info,
            layout_range,
            num_max_dispatch_tokens_per_rank,
            hidden,
            num_experts,
        ) = handle
        if self._use_fallback:
            if (
                self._fallback_next_combine_buffer is None
                or self._fallback_next_combine_buffer.shape
                != (
                    num_experts // self.group_size,
                    num_max_dispatch_tokens_per_rank * self.group_size,
                    hidden,
                )
            ):
                self._fallback_next_combine_buffer = torch.empty(
                    (
                        num_experts // self.group_size,
                        num_max_dispatch_tokens_per_rank * self.group_size,
                        hidden,
                    ),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
            return self._fallback_next_combine_buffer
        return self.runtime.get_next_combine_buffer(
            num_max_dispatch_tokens_per_rank, hidden, num_experts
        )

    # -----------------
    # Fallback helpers
    # -----------------
    class _DummyEvent:
        def current_stream_wait(self):
            torch.cuda.synchronize()

    @staticmethod
    def _fp8_cast(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        assert x.dim() == 2 and x.size(1) % 128 == 0
        scale_multiplier = float(
            os.environ.get("MOONCAKE_EP_FP8_SCALE_MULTIPLIER", "1.0")
        )
        try:
            from sglang.srt.layers.quantization.fp8_kernel import (
                sglang_per_token_group_quant_8bit,
            )

            enable_v2_raw = os.environ.get("MOONCAKE_EP_FP8_CAST_ENABLE_V2", "1").lower()
            enable_v2 = enable_v2_raw not in {"0", "false", "no", "off"}
            x_fp8, x_scales = sglang_per_token_group_quant_8bit(
                x=x.contiguous(),
                group_size=128,
                dst_dtype=torch.float8_e4m3fn,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=False,
                enable_v2=enable_v2,
            )
            if scale_multiplier != 1.0:
                x_scales = x_scales * scale_multiplier
            return x_fp8, x_scales
        except Exception:
            m, n = x.shape
            x_view = x.view(m, -1, 128)
            x_amax = x_view.abs().float().amax(dim=2).view(m, -1)
            x_scales = (x_amax / 448.0) * scale_multiplier
            x_inv_scale = torch.where(
                x_scales > 0, 1.0 / x_scales, torch.zeros_like(x_scales)
            )
            x_fp8 = (
                (x_view * x_inv_scale.unsqueeze(2)).to(torch.float8_e4m3fn).view(m, n)
            )
            return x_fp8, x_scales.view(m, -1)

    def _fallback_dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        active_ranks: Optional[torch.Tensor],
        num_max_dispatch_tokens_per_rank: int,
        num_experts: int,
        use_fp8: bool,
        return_recv_hook: bool,
    ):
        from mooncake.ep import get_active_ranks

        with torch.profiler.record_function("dispatch"):
            num_tokens, hidden = x.shape
            k = topk_idx.size(1)
            num_ranks = self.group_size
            num_local_experts = num_experts // num_ranks

            # Gather sizes first to handle variable num_tokens per rank
            num_tokens_tensor = torch.tensor(
                [num_tokens], dtype=torch.int32, device=x.device
            )
            num_tokens_list = [
                torch.zeros(1, dtype=torch.int32, device=x.device)
                for _ in range(num_ranks)
            ]
            dist.all_gather(num_tokens_list, num_tokens_tensor, group=self.group)
            num_tokens_per_rank = [int(t.item()) for t in num_tokens_list]
            invalid_active_counts = [
                i
                for i, v in enumerate(num_tokens_per_rank)
                if v < 0 or v > num_max_dispatch_tokens_per_rank
            ]
            if invalid_active_counts:
                effective_active_ranks = self._effective_active_ranks(
                    active_ranks, x.device
                ).tolist()
            else:
                effective_active_ranks = [1] * num_ranks
            recovering_from_rank_fault = any(v == 0 for v in effective_active_ranks)
            for i in range(num_ranks):
                if effective_active_ranks[i] == 0:
                    num_tokens_per_rank[i] = 0
            if invalid_active_counts and not recovering_from_rank_fault:
                raise RuntimeError(
                    f"Invalid fallback dispatch token counts: {num_tokens_per_rank}, "
                    f"limit={num_max_dispatch_tokens_per_rank}"
                )
            for i in invalid_active_counts:
                num_tokens_per_rank[i] = 0
            max_num_tokens = max(num_tokens_per_rank)

            # Pad inputs to max_num_tokens for all_gather (all ranks must have same shape).
            # The no-HCA Mooncake CPU-staging collective path has shown int64 metadata
            # corruption; expert IDs fit in int32, so gather routing metadata as int32.
            topk_idx_i32 = topk_idx.to(torch.int32)
            if num_tokens < max_num_tokens:
                pad_size = max_num_tokens - num_tokens
                x_padded = torch.cat(
                    [
                        x,
                        torch.zeros((pad_size, hidden), dtype=x.dtype, device=x.device),
                    ],
                    dim=0,
                )
                topk_padded = torch.cat(
                    [
                        topk_idx_i32,
                        torch.full(
                            (pad_size, k), -1, dtype=torch.int32, device=x.device
                        ),
                    ],
                    dim=0,
                )
            else:
                x_padded = x
                topk_padded = topk_idx_i32

            num_max_dispatch_tokens = num_ranks * num_max_dispatch_tokens_per_rank

            # Gather inputs from all ranks (all have same shape after padding)
            all_x = torch.empty(
                (num_ranks, max_num_tokens, hidden), dtype=x.dtype, device=x.device
            )
            dist.all_gather_into_tensor(all_x, x_padded, group=self.group)
            all_topk = torch.empty(
                (num_ranks, max_num_tokens, k), dtype=torch.int32, device=x.device
            )
            dist.all_gather_into_tensor(all_topk, topk_padded, group=self.group)

            # Prepare outputs per local expert
            recv_x_list: List[torch.Tensor] = []
            recv_x_scales_list: List[torch.Tensor] = []
            recv_count = torch.zeros(
                (num_local_experts,), dtype=torch.int32, device=x.device
            )
            recv_src_info = torch.full(
                (num_local_experts, num_max_dispatch_tokens),
                -1,
                dtype=torch.int32,
                device=x.device,
            )
            layout_range = torch.zeros(
                (num_local_experts, num_ranks), dtype=torch.int64, device=x.device
            )

            for le in range(num_local_experts):
                expert_id = self.rank * num_local_experts + le
                # Collect tokens from all ranks that route to this expert
                tokens_per_rank_tensors: List[torch.Tensor] = []
                for src_rank in range(num_ranks):
                    src_num_tokens = num_tokens_per_rank[src_rank]
                    src_topk = all_topk[
                        src_rank, :src_num_tokens
                    ]  # Only consider valid tokens
                    # Find tokens that route to this expert
                    pos = (
                        (src_topk == expert_id)
                        .any(dim=1)
                        .nonzero(as_tuple=False)
                        .view(-1)
                    )
                    tokens_per_rank_tensors.append(pos)

                # Build ordered list grouped by src_rank (matching CUDA kernel behavior)
                begin = 0
                ordered_src_ranks_list: List[torch.Tensor] = []
                ordered_token_indices_list: List[torch.Tensor] = []
                for src_rank, tokens in enumerate(tokens_per_rank_tensors):
                    count = tokens.numel()
                    if count > 0:
                        layout_range[le, src_rank] = (begin << 32) | count
                        ordered_src_ranks_list.append(torch.full_like(tokens, src_rank))
                        ordered_token_indices_list.append(tokens)
                        begin += count
                    else:
                        layout_range[le, src_rank] = 0

                if ordered_src_ranks_list:
                    ordered_src_ranks = torch.cat(ordered_src_ranks_list)
                    ordered_token_indices = torch.cat(ordered_token_indices_list)
                else:
                    ordered_src_ranks = torch.empty(
                        0, dtype=topk_idx.dtype, device=x.device
                    )
                    ordered_token_indices = torch.empty(
                        0, dtype=topk_idx.dtype, device=x.device
                    )

                num_valid = min(ordered_src_ranks.numel(), num_max_dispatch_tokens)
                recv_count[le] = num_valid

                # Materialize data
                if num_valid > 0:
                    gathered = all_x[
                        ordered_src_ranks[:num_valid], ordered_token_indices[:num_valid]
                    ]
                    src_meta = ordered_token_indices[:num_valid].to(dtype=torch.int32)
                else:
                    gathered = torch.empty(
                        (num_valid, hidden), dtype=torch.bfloat16, device=x.device
                    )
                    src_meta = torch.empty(
                        (num_valid,), dtype=torch.int32, device=x.device
                    )

                # Pad to full size
                if use_fp8:
                    pad = num_max_dispatch_tokens - num_valid
                    if pad > 0:
                        pad_tensor = torch.zeros(
                            (pad, hidden), dtype=torch.bfloat16, device=x.device
                        )
                        gathered = torch.cat([gathered, pad_tensor], dim=0)
                    fp8, scales = self._fp8_cast(gathered)
                    recv_x_list.append(fp8)
                    recv_x_scales_list.append(scales)
                else:
                    pad = num_max_dispatch_tokens - num_valid
                    if pad > 0:
                        pad_tensor = torch.zeros(
                            (pad, hidden), dtype=torch.bfloat16, device=x.device
                        )
                        gathered = torch.cat([gathered, pad_tensor], dim=0)
                    recv_x_list.append(gathered)

                # src info padded
                if num_valid > 0:
                    recv_src_info[le, :num_valid] = src_meta

            if use_fp8:
                packed_recv_x = (
                    torch.stack(recv_x_list, dim=0)
                    if len(recv_x_list) > 0
                    else torch.empty(
                        (0, num_max_dispatch_tokens, hidden),
                        dtype=torch.float8_e4m3fn,
                        device=x.device,
                    )
                )
                # Calculate scales shape correctly
                num_scales_per_token = hidden // 128
                packed_recv_x_scales = (
                    torch.stack(recv_x_scales_list, dim=0)
                    if len(recv_x_scales_list) > 0
                    else torch.empty(
                        (0, num_max_dispatch_tokens, num_scales_per_token),
                        dtype=torch.float32,
                        device=x.device,
                    )
                )
                # Match DeepEP low_latency_dispatch: logical shape is
                # [local_experts, tokens, hidden / 128], with scales laid out
                # column-major over tokens for DeepGEMM/TMA consumers.
                packed_recv_x_scales = (
                    packed_recv_x_scales.transpose(1, 2).contiguous().transpose(1, 2)
                )
            else:
                packed_recv_x = (
                    torch.stack(recv_x_list, dim=0)
                    if len(recv_x_list) > 0
                    else torch.empty(
                        (0, num_max_dispatch_tokens, hidden),
                        dtype=torch.bfloat16,
                        device=x.device,
                    )
                )
                packed_recv_x_scales = None

            # Allocate zero-copy buffer for next combine
            self._fallback_next_combine_buffer = torch.empty(
                (num_local_experts, num_max_dispatch_tokens, hidden),
                dtype=torch.bfloat16,
                device=x.device,
            )

            hook = (lambda: None) if return_recv_hook else (lambda: None)
            event = Buffer._DummyEvent()
            return (
                packed_recv_x,
                packed_recv_x_scales,
                recv_count,
                recv_src_info,
                layout_range,
                event,
                hook,
            )

    def _fallback_combine(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        active_ranks: Optional[torch.Tensor],
        src_info: torch.Tensor,
        layout_range: torch.Tensor,
        num_max_dispatch_tokens_per_rank: int,
        num_experts: int,
        zero_copy: bool,
        return_recv_hook: bool,
        out: Optional[torch.Tensor],
    ):
        from mooncake.ep import get_active_ranks

        with torch.profiler.record_function("combine"):
            num_tokens = topk_idx.size(0)
            hidden = (x if not zero_copy else self._fallback_next_combine_buffer).size(
                -1
            )
            num_ranks = self.group_size
            num_local_experts = num_experts // num_ranks

            # Gather sizes first to handle variable num_tokens per rank
            num_tokens_tensor = torch.tensor(
                [num_tokens], dtype=torch.int32, device=topk_idx.device
            )
            num_tokens_list = [
                torch.zeros(1, dtype=torch.int32, device=topk_idx.device)
                for _ in range(num_ranks)
            ]
            dist.all_gather(num_tokens_list, num_tokens_tensor, group=self.group)
            num_tokens_per_rank = [int(t.item()) for t in num_tokens_list]
            effective_active_ranks = self._effective_active_ranks(active_ranks, x.device).tolist()
            for i in range(num_ranks):
                if effective_active_ranks[i] == 0:
                    num_tokens_per_rank[i] = 0
            if any(v < 0 or v > num_max_dispatch_tokens_per_rank for v in num_tokens_per_rank):
                raise RuntimeError(
                    f"Invalid fallback combine token counts for active ranks: "
                    f"{num_tokens_per_rank}, limit={num_max_dispatch_tokens_per_rank}"
                )
            max_num_tokens = max(num_tokens_per_rank)

            # Gather routing info across ranks to fetch per-token weights.
            # Keep routing metadata int32 for no-HCA Mooncake CPU-staging collectives.
            k = topk_idx.size(1)
            topk_idx_i32 = topk_idx.to(torch.int32)
            # Pad to max_num_tokens for all_gather
            if num_tokens < max_num_tokens:
                pad_size = max_num_tokens - num_tokens
                topk_padded = torch.cat(
                    [
                        topk_idx_i32,
                        torch.full(
                            (pad_size, k),
                            -1,
                            dtype=torch.int32,
                            device=topk_idx.device,
                        ),
                    ],
                    dim=0,
                )
                topk_w_padded = torch.cat(
                    [
                        topk_weights,
                        torch.zeros(
                            (pad_size, k),
                            dtype=topk_weights.dtype,
                            device=topk_weights.device,
                        ),
                    ],
                    dim=0,
                )
            else:
                topk_padded = topk_idx_i32
                topk_w_padded = topk_weights

            all_topk_idx = torch.empty(
                (num_ranks, max_num_tokens, k),
                dtype=torch.int32,
                device=topk_idx.device,
            )
            dist.all_gather_into_tensor(all_topk_idx, topk_padded, group=self.group)
            all_topk_w = torch.empty(
                (num_ranks, max_num_tokens, k),
                dtype=topk_weights.dtype,
                device=topk_weights.device,
            )
            dist.all_gather_into_tensor(all_topk_w, topk_w_padded, group=self.group)

            expert_buffers = self._fallback_next_combine_buffer if zero_copy else x
            # Ensure bf16 input for accumulation
            if expert_buffers.dtype != torch.bfloat16:
                # FP8 path should already have been cast back by caller before combine in tests
                expert_buffers = expert_buffers.to(torch.bfloat16)

            # Build send buffer [num_ranks, max_num_tokens, hidden]
            send_buf = torch.zeros(
                (num_ranks, max_num_tokens, hidden),
                dtype=torch.bfloat16,
                device=expert_buffers.device,
            )

            for le in range(num_local_experts):
                expert_id = self.rank * num_local_experts + le
                # layout_range[le, j]: upper 32 begin, lower 32 count
                for src_rank in range(num_ranks):
                    entry = layout_range[le, src_rank]
                    begin = (entry >> 32).item() & 0xFFFFFFFF
                    count = (entry & ((1 << 32) - 1)).item()
                    if count == 0:
                        continue
                    tokens = src_info[le, begin : begin + count].to(torch.long)
                    contrib = expert_buffers[le, begin : begin + count]

                    # Get source rank's actual token count and validate tokens
                    src_num_tokens = num_tokens_per_rank[src_rank]
                    valid_mask = tokens < src_num_tokens

                    if valid_mask.any():
                        tokens_valid = tokens[valid_mask]
                        contrib_valid = contrib[valid_mask]

                        # Find the per-token weight for this expert on src_rank
                        idx_rows = all_topk_idx[
                            src_rank, tokens_valid
                        ]  # [count_valid, k]
                        w_rows = all_topk_w[src_rank, tokens_valid]  # [count_valid, k]
                        mask = idx_rows == expert_id
                        weights = (w_rows * mask).sum(dim=1).view(-1, 1)
                        send_buf[src_rank, tokens_valid] += contrib_valid * weights

            # All-reduce then take local slice (only valid tokens)
            dist.all_reduce(send_buf, group=self.group)
            combined_x = send_buf[self.rank, :num_tokens]

            # Write to out if provided
            if out is not None:
                out.copy_(combined_x)
                combined = out
            else:
                combined = combined_x

            hook = (lambda: None) if return_recv_hook else (lambda: None)
            event = Buffer._DummyEvent()
            return combined, event, hook
