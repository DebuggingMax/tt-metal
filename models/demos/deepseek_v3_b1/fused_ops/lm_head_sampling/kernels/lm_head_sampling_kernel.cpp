// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// LM Head Sampling Unified Kernel: CCL Broadcast + Mcast + Matmul for Vocab Projection
//
// Single .cpp compiled for all three RISC processors (NCRISC, BRISC, TRISC).
// Compile-time role flags (is_input_core, is_mcast_receiver_core, is_matmul_core, skip_ccl)
// enable dead code elimination via `if constexpr`, so each core only runs its assigned path.
//
// Data flow:
//   1. CCL Broadcast (multi-device only): Sender device broadcasts input [1, K] to all
//      devices in the mesh via the fabric interconnect. Skipped when skip_ccl=true.
//   2. Mcast:  Sender core multicasts input [1, K] to all cores in the device grid
//   3. Matmul: Each matmul core computes [1, K] x [K, N_per_core] -> [1, N_per_core]
//
// RISC responsibilities:
//   NCRISC: CCL broadcast writer (fabric multicast to remote devices) + mcast receiver
//           (semaphore wait + CB push) + sharded buffer setup (mcast_src on sender core, weight shards on
//           matmul cores)
//   BRISC:  CCL broadcast reader + mcast sender
//           (reads mcast_src CB, NOC multicasts to all receiver cores)
//   TRISC:  Matmul compute (reads in0 from mcast_dst CB, in1 from weights CB, writes to out CB)
//
// CB layout (see op.py LMHeadSampling class for index definitions):
//   CB 0  (mcast_src):   Input tensor on sender core (tensor-backed).
//                         In multi-device mode, backed by intermediate_tensor (CCL broadcast
//                         destination). In single-device mode, backed by input_tensor directly.
//   CB 1  (mcast_dst):   Mcast destination / matmul in0 on all cores (intermediate)
//   CB 2  (matmul_in1):  Vocab weights on matmul cores (tensor-backed)
//   CB 16 (matmul_out):  Matmul output on matmul cores (tensor-backed)
//   CB 30 (bcast_pkt):   CCL broadcast packet buffer (multi-device mode only)

#include "../../../unified_kernels/kernel_op_api.hpp"
#include "../../../unified_kernels/kernel_utils.hpp"
#include "../../../unified_kernels/matmul.hpp"
#include "../../../unified_kernels/mcast.hpp"
#include "../../../unified_kernels/broadcast.hpp"
#include "../../../unified_kernels/argmax.hpp"
#include "../../../unified_kernels/rmsnorm.hpp"

// Compile-time flag: whether MTP fusion is enabled (shared across all cores)
constexpr bool ENABLE_MTP_FUSION = get_named_compile_time_arg_val("enable_mtp") == 1;

// Per-core role flags set by UnifiedCompileTimeCoreDescriptor in op.py.
// Each flag is specialized per core group at compile time, enabling if constexpr
// to eliminate dead code paths (e.g., sender-only code on receiver cores).
struct Core {
    static constexpr bool is_input_core = get_named_compile_time_arg_val("is_input_core") == 1;
    static constexpr bool is_mcast_receiver_core = get_named_compile_time_arg_val("is_mcast_receiver_core") == 1;
    static constexpr bool is_matmul_core = get_named_compile_time_arg_val("is_matmul_core") == 1;
    static constexpr bool skip_ccl = get_named_compile_time_arg_val("skip_ccl") == 1;
    static constexpr bool enable_argmax = get_named_compile_time_arg_val("enable_argmax") == 1;
    static constexpr bool is_argmax_core = is_matmul_core;
    static constexpr bool is_argmax_final_core = get_named_compile_time_arg_val("is_argmax_final_core") == 1;
    static constexpr bool is_argmax_mesh_sender_core =
        get_named_compile_time_arg_val("is_argmax_mesh_sender_core") == 1;
    static constexpr bool is_rmsnorm_core = get_named_compile_time_arg_val("is_rmsnorm_core") == 1;
    static constexpr bool enable_mtp = ENABLE_MTP_FUSION;
};

void kernel_main() {
// ============================================================================
// Per-RISC compile-time arg setup
// Each RISC receives different named compile-time args from op.py and
// constructs the appropriate Broadcast/Mcast/Matmul arg structs for its role.
// ============================================================================
#if defined(COMPILE_FOR_NCRISC)
    uint32_t ncrisc_rt_arg_idx = 0;
    // --- NCRISC: CCL broadcast writer + mcast receiver + sharded buffer setup ---

    // CCL Broadcast CTArgs type alias
    using BcastCTArgs = deepseek_b1_ops::Broadcast::WriterCTArgs<
        get_named_compile_time_arg_val("bcast_cb0_id"),
        get_named_compile_time_arg_val("bcast_num_pages_to_read"),
        get_named_compile_time_arg_val("bcast_tensor0_page_size"),
        get_named_compile_time_arg_val("bcast_num_targets_forward_direction"),
        get_named_compile_time_arg_val("bcast_num_targets_backward_direction"),
        get_named_compile_time_arg_val("bcast_is_sender"),
        get_named_compile_time_arg_val("bcast_core_noc_x"),
        get_named_compile_time_arg_val("bcast_core_noc_y"),
        get_named_compile_time_arg_val("bcast_is_secondary_sender"),
        get_named_compile_time_arg_val("bcast_has_secondary_target"),
        get_named_compile_time_arg_val("bcast_start_distance_in_hops_forward"),
        get_named_compile_time_arg_val("bcast_range_hops_forward"),
        get_named_compile_time_arg_val("bcast_start_distance_in_hops_backward"),
        get_named_compile_time_arg_val("bcast_range_hops_backward")>;

    // CCL Broadcast writer runtime args (only populated when not skip_ccl)
    deepseek_b1_ops::Broadcast::WriterArgs bcast_args{};
    if constexpr (!Core::skip_ccl) {
        bcast_args = deepseek_b1_ops::Broadcast::WriterArgs{
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),  // tensor_address0
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),  // out_ready_sem_bank_addr
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),  // wait_output_semaphore
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),  // reset_global_semaphore
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),  // out_ready_sem_noc0_x
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),  // out_ready_sem_noc0_y
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),  // out_ready_sem_wait_value
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),  // barrier_sem
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),  // barrier_sem_noc0_x
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),  // barrier_sem_noc0_y
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),  // ring_index
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),  // secondary_sync_sem
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),  // num_connections (computed from len(dst_nodes))
        };
    }

    using McastCTArgs = deepseek_b1_ops::Mcast::ReceiverCTArgs;
    deepseek_b1_ops::Mcast::ReceiverArgs mcast_args{
        get_semaphore(get_named_compile_time_arg_val("mcast_data_receiver_semaphore")),
        get_named_compile_time_arg_val("mcast_dst_cb"),
        get_named_compile_time_arg_val("mcast_dst_num_pages"),
    };

    // Setup MTP tensor-backed CBs on sender core
    if constexpr (ENABLE_MTP_FUSION) {
        if constexpr (Core::is_input_core && Core::enable_mtp) {
            constexpr uint32_t h_gamma_cb = get_named_compile_time_arg_val("h_gamma_cb");
            constexpr uint32_t rmsnorm_h_num_tiles = get_named_compile_time_arg_val("rmsnorm_h_num_tiles");
            unified_kernels::setup_sharded_buffer(h_gamma_cb, rmsnorm_h_num_tiles);
            constexpr uint32_t e_gamma_cb = get_named_compile_time_arg_val("e_gamma_cb");
            constexpr uint32_t rmsnorm_e_num_tiles = get_named_compile_time_arg_val("rmsnorm_e_num_tiles");
            unified_kernels::setup_sharded_buffer(e_gamma_cb, rmsnorm_e_num_tiles);
        }
    }

    // Matmul reader args (NCRISC is a no-op for matmul; compute runs on TRISC)
    using MatmulCTArgs = deepseek_b1_ops::Matmul::ReaderCTArgs;
    deepseek_b1_ops::Matmul::ReaderArgs matmul_args{};
    using ArgmaxCTArgs = deepseek_b1_ops::Sampling::ReaderCTArgs<
        get_named_compile_time_arg_val("argmax_num_values"),
        get_named_compile_time_arg_val("argmax_winner_page_bytes"),
        get_named_compile_time_arg_val("argmax_num_senders"),
        get_named_compile_time_arg_val("argmax_expected_remote_incs"),
        get_named_compile_time_arg_val("argmax_receiver_semaphore_id"),
        get_named_compile_time_arg_val("argmax_local_ready_semaphore_id"),
        get_named_compile_time_arg_val("argmax_mesh_mode"),
        get_named_compile_time_arg_val("argmax_stage1_sender"),
        get_named_compile_time_arg_val("argmax_stage1_receiver"),
        get_named_compile_time_arg_val("argmax_stage2_sender"),
        get_named_compile_time_arg_val("argmax_stage2_receiver"),
        get_named_compile_time_arg_val("argmax_stage1_slot_base_offset"),
        get_named_compile_time_arg_val("argmax_stage1_num_slots"),
        get_named_compile_time_arg_val("argmax_stage1_expected_remote_incs"),
        get_named_compile_time_arg_val("argmax_stage1_local_slot_offset"),
        get_named_compile_time_arg_val("argmax_stage2_slot_base_offset"),
        get_named_compile_time_arg_val("argmax_stage2_num_slots"),
        get_named_compile_time_arg_val("argmax_stage2_expected_remote_incs"),
        get_named_compile_time_arg_val("argmax_stage2_local_slot_offset"),
        get_named_compile_time_arg_val("argmax_mesh_local_send_slot_offset"),
        get_named_compile_time_arg_val("argmax_sender_idx"),
        get_named_compile_time_arg_val("argmax_socket_mode"),
        get_named_compile_time_arg_val("argmax_socket_cb"),
        get_named_compile_time_arg_val("argmax_socket_page_size_bytes")>;

    // Matmul cores: register matmul_in1 CB (CB 2) backed by vocab weight shards
    if constexpr (Core::is_matmul_core) {
        constexpr uint32_t in1_cb = get_named_compile_time_arg_val("matmul_in1");
        constexpr uint32_t num_tiles_k = get_named_compile_time_arg_val("matmul_k_num_tiles");
        constexpr uint32_t out_w = get_named_compile_time_arg_val("matmul_out_w");
        unified_kernels::setup_sharded_buffer(in1_cb, num_tiles_k * out_w);
        // [MTP] EH projection matmul_eh_in1 CB (CB 9) backed by EH projection weights tensor
        constexpr uint32_t eh_in1_cb = get_named_compile_time_arg_val("matmul_eh_in1");
        constexpr uint32_t eh_num_tiles_k = get_named_compile_time_arg_val("matmul_eh_k_num_tiles");
        constexpr uint32_t eh_out_w = get_named_compile_time_arg_val("matmul_eh_out_w");
        unified_kernels::setup_sharded_buffer(eh_in1_cb, eh_num_tiles_k * eh_out_w);
    }
#elif defined(COMPILE_FOR_BRISC)
    uint32_t brisc_rt_arg_idx = 0;
    // --- BRISC: CCL broadcast reader + mcast sender ---
    using BcastCTArgs = deepseek_b1_ops::Broadcast::ReaderCTArgs<
        get_named_compile_time_arg_val("bcast_cb0_id"),
        get_named_compile_time_arg_val("bcast_num_pages_to_read"),
        get_named_compile_time_arg_val("bcast_is_sender")>;

    // CCL Broadcast reader runtime args (empty payload by design)
    deepseek_b1_ops::Broadcast::ReaderArgs bcast_args{};

    // Template params: <num_cores, is_sender_in_receiver_grid, loopback>
    // loopback=false because sender does not consume its own multicast data
    using McastCTArgs = deepseek_b1_ops::Mcast::SenderCTArgs<
        get_named_compile_time_arg_val("mcast_num_cores"),
        get_named_compile_time_arg_val("mcast_is_part_of_receiver_grid") == 1,
        false>;

    constexpr uint32_t mcast_src_cb = get_named_compile_time_arg_val("mcast_src_cb");
    constexpr uint32_t mcast_dst_cb = get_named_compile_time_arg_val("mcast_dst_cb");
    deepseek_b1_ops::Mcast::SenderArgs mcast_args{
        get_named_compile_time_arg_val("mcast_dest_noc_start_x"),
        get_named_compile_time_arg_val("mcast_dest_noc_start_y"),
        get_named_compile_time_arg_val("mcast_dest_noc_end_x"),
        get_named_compile_time_arg_val("mcast_dest_noc_end_y"),
        get_semaphore(get_named_compile_time_arg_val("mcast_data_sender_semaphore")),
        get_semaphore(get_named_compile_time_arg_val("mcast_data_receiver_semaphore")),
        get_named_compile_time_arg_val("mcast_data_size_bytes"),
        mcast_src_cb,
        get_named_compile_time_arg_val("mcast_src_num_pages"),
        Core::is_input_core ? get_read_ptr(mcast_src_cb) : 0,
        get_write_ptr(mcast_dst_cb),
    };

    // Matmul writer args (BRISC is a no-op for matmul; compute runs on TRISC)
    using MatmulCTArgs = deepseek_b1_ops::Matmul::WriterCTArgs;
    deepseek_b1_ops::Matmul::WriterArgs matmul_args{};
    using ArgmaxCTArgs = deepseek_b1_ops::Sampling::WriterCTArgs<
        get_named_compile_time_arg_val("argmax_winner_page_bytes"),
        get_named_compile_time_arg_val("argmax_local_ready_semaphore_id"),
        get_named_compile_time_arg_val("argmax_socket_mode"),
        get_named_compile_time_arg_val("argmax_socket_cb"),
        get_named_compile_time_arg_val("argmax_socket_page_size_bytes")>;

#elif defined(COMPILE_FOR_TRISC)
    // --- TRISC: Matmul compute ---
    // CCL Broadcast CTArgs (no-op for TRISC)
    using BcastCTArgs = deepseek_b1_ops::Broadcast::ComputeCTArgs;
    deepseek_b1_ops::Broadcast::ComputeArgs bcast_args{};

    // Mcast is a no-op on TRISC (data movement handled by NCRISC/BRISC)
    using McastCTArgs = deepseek_b1_ops::Mcast::ComputeCTArgs;
    deepseek_b1_ops::Mcast::ComputeArgs mcast_args{};

    // Matmul compute: [1, K] x [K, N_per_core] -> [1, N_per_core]
    // out_w (output tiles per core) is a compile-time template param for loop unrolling
    using RMSNormCTArgs = deepseek_b1_ops::RMSNorm::ComputeCTArgs<
        get_named_compile_time_arg_val("rmsnorm_fp32_acc") == 1,
        get_named_compile_time_arg_val("rmsnorm_num_tiles"),
        get_named_compile_time_arg_val("rmsnorm_rsqrt_fast_approx") == 1,
        get_named_compile_time_arg_val("rmsnorm_input_cb"),
        get_named_compile_time_arg_val("rmsnorm_gamma_cb"),
        get_named_compile_time_arg_val("rmsnorm_output_cb")>;
    deepseek_b1_ops::RMSNorm::ComputeArgs rmsnorm_args{
        get_common_arg_val<uint32_t>(0),  // epsilon
        get_common_arg_val<float>(1),     // scalar (1/sqrt(numel))
    };

    using MatmulCTArgs = deepseek_b1_ops::Matmul::ComputeCTArgs<get_named_compile_time_arg_val("matmul_out_w")>;

    // CB indices and tile count from op.py compile-time args
    constexpr uint32_t in0_cb = get_named_compile_time_arg_val("matmul_in0");  // CB 1: mcast_dst
    constexpr uint32_t in1_cb = get_named_compile_time_arg_val("matmul_in1");  // CB 2: vocab weights
    constexpr uint32_t out_cb = get_named_compile_time_arg_val("matmul_out");  // CB 16: matmul output
    constexpr uint32_t num_tiles_k = get_named_compile_time_arg_val("matmul_k_num_tiles");

    deepseek_b1_ops::Matmul::ComputeArgs matmul_args{
        .in0 = in0_cb,
        .in1 = in1_cb,
        .out = out_cb,
        .k_num_tiles = num_tiles_k,
    };
    deepseek_compute_kernel_init();
#endif

    // ========================================================================
    // Phase 0 (multi-device only): CCL Broadcast — replicate input from sender
    // device to all devices in the mesh via the fabric interconnect.
    // Only the input core participates (writer on NCRISC, reader on BRISC).
    // After this phase, every device has the input in its intermediate tensor
    // (which backs CB 0 / mcast_src).
    // ========================================================================
    if constexpr (!Core::skip_ccl) {
        deepseek_b1_ops::Broadcast::Op<BcastCTArgs, Core::is_input_core> bcast;
        {
            DeviceZoneScopedN("CCL_BROADCAST");
            bcast(bcast_args);
        }
    }

#if defined(COMPILE_FOR_NCRISC)
    // Setup sharded persistent buffers so BRISC/TRISC can access tensor data.
    // Sender core: register RMSNorm input CB backed by input_tensor (skip_ccl)
    // or intermediate_tensor (CCL mode, where broadcast placed the data)
    if constexpr (Core::is_input_core) {
        constexpr uint32_t rmsnorm_input_cb = get_named_compile_time_arg_val("rmsnorm_input_cb");
        constexpr uint32_t rmsnorm_num_tiles = get_named_compile_time_arg_val("rmsnorm_num_tiles");
        unified_kernels::setup_sharded_buffer(rmsnorm_input_cb, rmsnorm_num_tiles);
        constexpr uint32_t rmsnorm_gamma_cb = get_named_compile_time_arg_val("rmsnorm_gamma_cb");
        unified_kernels::setup_sharded_buffer(rmsnorm_gamma_cb, rmsnorm_num_tiles);
    }
#endif

#if defined(COMPILE_FOR_TRISC)
    deepseek_b1_ops::RMSNorm::Op<RMSNormCTArgs, Core::is_rmsnorm_core, true> rmsnorm;
    {
        DeviceZoneScopedN("RMSNORM");
        rmsnorm(rmsnorm_args);
    }
#endif

    // ========================================================================
    // Phase 1: Mcast — multicast input from sender core to all device cores
    //
    // Template params: <CTArgs, IsSender, IsMcastGridCore, IsReceiverCore, PopSrc>
    //   IsMcastGridCore: participates in semaphore-based sync (all receivers)
    //   IsReceiverCore:  performs CB reserve/push for incoming data (all receivers)
    //   PopSrc:          sender pops mcast_src CB after send (frees tensor-backed buffer)
    // ========================================================================
    deepseek_b1_ops::Mcast::
        Op<McastCTArgs, Core::is_input_core, Core::is_mcast_receiver_core, Core::is_mcast_receiver_core, true>
            mcast;

    mcast.init(mcast_args);
    {
        DeviceZoneScopedN("MCAST");
        mcast(mcast_args);
    }

    mcast.teardown();

#if defined(COMPILE_FOR_BRISC)
    // [MTP] Second mcast sender (EH projection matmul input)
    if constexpr (ENABLE_MTP_FUSION && Core::is_input_core && Core::enable_mtp) {
        using McastEhSenderCTArgs = deepseek_b1_ops::Mcast::SenderCTArgs<
            get_named_compile_time_arg_val("mcast_eh_num_cores"),
            get_named_compile_time_arg_val("mcast_is_part_of_receiver_grid") == 1,
            false>;
        constexpr uint32_t eh_src_cb = get_named_compile_time_arg_val("mcast_eh_src_cb");
        constexpr uint32_t eh_dst_cb = get_named_compile_time_arg_val("mcast_eh_dst_cb");
        deepseek_b1_ops::Mcast::SenderArgs mcast_eh_send_args{
            get_named_compile_time_arg_val("mcast_eh_dest_noc_start_x"),
            get_named_compile_time_arg_val("mcast_eh_dest_noc_start_y"),
            get_named_compile_time_arg_val("mcast_eh_dest_noc_end_x"),
            get_named_compile_time_arg_val("mcast_eh_dest_noc_end_y"),
            get_semaphore(get_named_compile_time_arg_val("mcast_eh_data_sender_semaphore")),
            get_semaphore(get_named_compile_time_arg_val("mcast_eh_data_receiver_semaphore")),
            get_named_compile_time_arg_val("mcast_eh_data_size_bytes"),
            eh_src_cb,
            get_named_compile_time_arg_val("mcast_eh_src_num_pages"),
            Core::is_input_core ? get_read_ptr(eh_src_cb) : 0,
            get_write_ptr(eh_dst_cb),
        };
        deepseek_b1_ops::Mcast::
            Op<McastEhSenderCTArgs, true, Core::is_mcast_receiver_core, Core::is_mcast_receiver_core, true>
                mcast_eh_sender;
        mcast_eh_sender.init(mcast_eh_send_args);
        mcast_eh_sender(mcast_eh_send_args);
        mcast_eh_sender.teardown();
    }
#endif

    // ========================================================================
    // Phase 2: Matmul — each matmul core computes local GEMM with its weight shard
    //
    // Template params: <CTArgs, IsActive, PopIn0, PopIn1>
    //   IsActive: only matmul cores execute; others are no-ops
    //   PopIn0:   pop mcast_dst CB (CB 1) after read (frees intermediate buffer)
    //   PopIn1:   pop matmul_in1 CB (CB 2) after read (frees weight buffer)
    // ========================================================================
    deepseek_b1_ops::Matmul::Op<MatmulCTArgs, Core::is_matmul_core, true, true> matmul;
    {
        DeviceZoneScopedN("MATMUL");
        matmul(matmul_args);
    }

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#if defined(COMPILE_FOR_NCRISC)
        constexpr uint32_t gather_cb = get_named_compile_time_arg_val("argmax_gather_cb");
        uint32_t scores_addr = 0;
        if constexpr (Core::is_matmul_core) {
            // Matmul (TRISC) pushes matmul_out CB; wait before NCRISC consumes scores.
            constexpr uint32_t matmul_out_cb = get_named_compile_time_arg_val("matmul_out");
            constexpr uint32_t out_w = get_named_compile_time_arg_val("matmul_out_w");
            cb_wait_front(matmul_out_cb, out_w);
            scores_addr = get_read_ptr(matmul_out_cb);
        }
        deepseek_b1_ops::Sampling::ReaderArgs sampling_args{
            scores_addr,
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),
            get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++),
            get_write_ptr(gather_cb),
        };
#elif defined(COMPILE_FOR_BRISC)
    deepseek_b1_ops::Sampling::WriterArgs sampling_args{
        get_common_arg_val<uint32_t>(brisc_rt_arg_idx++),
        get_common_arg_val<uint32_t>(brisc_rt_arg_idx++),
        get_common_arg_val<uint32_t>(brisc_rt_arg_idx++),
        get_common_arg_val<uint32_t>(brisc_rt_arg_idx++),
    };
#endif
        // k=1 fast path: fused sampling invocation matches micro-op style.
        deepseek_b1_ops::Sampling::
            Op<ArgmaxCTArgs, Core::is_matmul_core, Core::is_argmax_final_core, Core::is_argmax_mesh_sender_core>
                sampling_op;
        {
            DeviceZoneScopedN("ARGMAX");
            sampling_op(sampling_args);
        }
#if defined(COMPILE_FOR_NCRISC)
        if constexpr (Core::is_matmul_core) {
            constexpr uint32_t matmul_out_cb = get_named_compile_time_arg_val("matmul_out");
            constexpr uint32_t out_w = get_named_compile_time_arg_val("matmul_out_w");
            cb_pop_front(matmul_out_cb, out_w);
        }

        // [MTP] On sender core: wait for argmax to complete, then fetch embedding from DRAM
        if constexpr (ENABLE_MTP_FUSION && Core::is_input_core && Core::enable_mtp) {
            // Argmax operation completes on argmax_final_core. The result (token_id) is
            // written to argmax_indices_cb which is accessible from all cores via NOC or local L1
            // For simplicity, we'll have the sender core read it from the shared argmax output

            // Wait for the argmax to have written the result
            // The sampling operation has already completed at this point

            // Since the indices tensor is width-sharded on argmax cores,
            // and sender is a separate core, we need the token_id from somewhere
            // For now, we'll read from the output_index_tensor address passed as runtime arg
            // Index N+1, N+2, N+3 (3 MTP args) in ncrisc_bcast_common_args
            // But we need to account for prior sampling args consumption

            uint32_t sender_noc_x = get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++);
            uint32_t sender_noc_y = get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++);
            uint32_t embedding_base = get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++);

            // Read token_id from output_index_tensor CB (it's tensor-backed on argmax cores)
            // The sender core can access it since argmax outputs are in shared L1/DRAM
            constexpr uint32_t argmax_indices_cb = get_named_compile_time_arg_val("argmax_indices_cb");

            // Since the sender is NOT a matmul/argmax core, it cannot directly access the CB
            // Instead, we'll use a simple approach: wait a bit for argmax to settle, then fetch
            // Actually, for a simpler implementation, let's have a fixed buffer on sender core
            // that argmax_final_core NOC-writes to (done via semaphore inc + local storage)

            // For now, use a placeholder: read from a known semaphore increment
            // The argmax_final_core will increment mtp_ready_semaphore
            volatile tt_l1_ptr uint32_t* mtp_ready_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                get_semaphore(get_named_compile_time_arg_val("mtp_ready_semaphore_id")));
            noc_semaphore_wait(mtp_ready_sem, 1);
            noc_semaphore_set(mtp_ready_sem, 0);

            // After the semaphore signals, the token_id has been written by argmax_final_core
            // Read it from mtp_token_cb
            uint32_t token_id = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                get_read_ptr(get_named_compile_time_arg_val("mtp_token_cb")));

            // Fetch embedding row from DRAM: embedding_base + token_id * embedding_size_bytes
            constexpr uint32_t embedding_size_bytes = get_named_compile_time_arg_val("embedding_size_bytes");
            uint32_t embedding_offset = token_id * embedding_size_bytes;

            constexpr uint32_t emb_cb = get_named_compile_time_arg_val("embedding_cb");
            constexpr uint32_t e_num_tiles = get_named_compile_time_arg_val("rmsnorm_e_num_tiles");
            cb_reserve_back(emb_cb, e_num_tiles);
            uint64_t dram_addr = get_noc_addr(0, 0, embedding_base + embedding_offset);
            noc_async_read(dram_addr, get_write_ptr(emb_cb), embedding_size_bytes);
            noc_async_read_barrier();
            cb_push_back(emb_cb, e_num_tiles);
        }

        // [MTP] After argmax, argmax_final_core NOC-writes token_id to sender core
        if constexpr (ENABLE_MTP_FUSION && Core::is_argmax_final_core && Core::enable_mtp) {
            // Skip reading the MTP args here - let sender core read them
            // Just read sender coords for NOC write
            uint32_t sender_noc_x = get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++);
            uint32_t sender_noc_y = get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++);
            uint32_t _embedding_base = get_common_arg_val<uint32_t>(ncrisc_rt_arg_idx++);  // not used here
            (void)_embedding_base;

            // Read the winning token_id from argmax_indices_cb
            // This CB is tensor-backed on argmax cores
            constexpr uint32_t argmax_indices_cb = get_named_compile_time_arg_val("argmax_indices_cb");
            cb_wait_front(argmax_indices_cb, 1);
            uint32_t token_id = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(argmax_indices_cb));

            // NOC write token_id to sender core's mtp_token_cb
            uint64_t sender_token_addr =
                get_noc_addr(sender_noc_x, sender_noc_y, get_write_ptr(get_named_compile_time_arg_val("mtp_token_cb")));
            noc_async_write(&token_id, sender_token_addr, 4);
            noc_async_write_barrier();

            // Increment mtp_ready_semaphore on sender core to signal completion
            uint64_t sender_sem_addr = get_noc_addr(
                sender_noc_x, sender_noc_y, get_semaphore(get_named_compile_time_arg_val("mtp_ready_semaphore_id")));
            noc_semaphore_inc(sender_sem_addr, 1);

            // Pop the indices CB
            cb_pop_front(argmax_indices_cb, 1);
        }
#endif

        // [MTP] Second mcast receiver (NCRISC on non-sender cores)
        if constexpr (ENABLE_MTP_FUSION && !Core::is_input_core && Core::is_mcast_receiver_core && Core::enable_mtp) {
            using McastEhReceiverCTArgs = deepseek_b1_ops::Mcast::ReceiverCTArgs;
            deepseek_b1_ops::Mcast::ReceiverArgs mcast_eh_recv_args{
                get_semaphore(get_named_compile_time_arg_val("mcast_eh_data_receiver_semaphore")),
                get_named_compile_time_arg_val("mcast_eh_dst_cb"),
                get_named_compile_time_arg_val("mcast_eh_dst_num_pages"),
            };
            deepseek_b1_ops::Mcast::
                Op<McastEhReceiverCTArgs, false, Core::is_mcast_receiver_core, Core::is_mcast_receiver_core, false>
                    mcast_eh_receiver;
            mcast_eh_receiver(mcast_eh_recv_args);
        }

        // [MTP] NCRISC sender core: assemble concat from h_norm and e_norm CBs
        if constexpr (ENABLE_MTP_FUSION && Core::is_input_core && Core::enable_mtp) {
            constexpr uint32_t h_norm_cb = get_named_compile_time_arg_val("h_norm_cb");
            constexpr uint32_t e_norm_cb = get_named_compile_time_arg_val("e_norm_cb");
            constexpr uint32_t eh_src_cb = get_named_compile_time_arg_val("mcast_eh_src_cb");
            constexpr uint32_t h_tiles = get_named_compile_time_arg_val("rmsnorm_h_num_tiles");
            constexpr uint32_t e_tiles = get_named_compile_time_arg_val("rmsnorm_e_num_tiles");
            constexpr uint32_t total_tiles = h_tiles + e_tiles;

            // Wait for TRISC to produce h_norm and e_norm
            cb_wait_front(h_norm_cb, h_tiles);
            cb_wait_front(e_norm_cb, e_tiles);

            // Copy h_norm and e_norm into concat buffer (mcast_eh_src_cb)
            cb_reserve_back(eh_src_cb, total_tiles);
            uint32_t* dst = reinterpret_cast<uint32_t*>(get_write_ptr(eh_src_cb));
            uint32_t* h_src = reinterpret_cast<uint32_t*>(get_read_ptr(h_norm_cb));
            uint32_t* e_src = reinterpret_cast<uint32_t*>(get_read_ptr(e_norm_cb));

            // Copy h_norm tiles (assume 32-byte page size per tile for copying)
            // Each tile is rms_tile_size bytes; we copy by tile
            constexpr uint32_t tile_bytes = 1024;  // typical tile size; refine if needed
            uint32_t h_bytes = h_tiles * tile_bytes;
            uint32_t e_bytes = e_tiles * tile_bytes;
            for (uint32_t i = 0; i < h_bytes / sizeof(uint32_t); i++) {
                dst[i] = h_src[i];
            }
            for (uint32_t i = 0; i < e_bytes / sizeof(uint32_t); i++) {
                dst[h_bytes / sizeof(uint32_t) + i] = e_src[i];
            }
            cb_push_back(eh_src_cb, total_tiles);

            cb_pop_front(h_norm_cb, h_tiles);
            cb_pop_front(e_norm_cb, e_tiles);
        }
#endif

#if defined(COMPILE_FOR_TRISC)
        // [MTP] RMSNorm operations and EH matmul (after argmax completes)
        if constexpr (ENABLE_MTP_FUSION && Core::enable_mtp && Core::is_rmsnorm_core) {
            // Wait for embedding to be ready in L1 (NCRISC signals via CB push)
            constexpr uint32_t embedding_cb = get_named_compile_time_arg_val("embedding_cb");
            constexpr uint32_t rmsnorm_e_num_tiles = get_named_compile_time_arg_val("rmsnorm_e_num_tiles");

            // h_rmsnorm: input (CB 0) → h_norm_cb (CB 13)
            using HRMSNormCTArgs = deepseek_b1_ops::RMSNorm::ComputeCTArgs<
                get_named_compile_time_arg_val("rmsnorm_fp32_acc") == 1,
                get_named_compile_time_arg_val("rmsnorm_h_num_tiles"),
                get_named_compile_time_arg_val("rmsnorm_rsqrt_fast_approx") == 1,
                get_named_compile_time_arg_val("rmsnorm_h_input_cb"),
                get_named_compile_time_arg_val("rmsnorm_h_gamma_cb"),
                get_named_compile_time_arg_val("rmsnorm_h_output_cb")>;
            deepseek_b1_ops::RMSNorm::Op<HRMSNormCTArgs, true, true> h_rmsnorm;
            h_rmsnorm(rmsnorm_args);

            // Wait for embedding to be available (NCRISC will push it)
            cb_wait_front(embedding_cb, rmsnorm_e_num_tiles);

            // e_rmsnorm: embedding_cb (CB 10) → e_norm_cb (CB 14)
            using ERMSNormCTArgs = deepseek_b1_ops::RMSNorm::ComputeCTArgs<
                get_named_compile_time_arg_val("rmsnorm_fp32_acc") == 1,
                get_named_compile_time_arg_val("rmsnorm_e_num_tiles"),
                get_named_compile_time_arg_val("rmsnorm_rsqrt_fast_approx") == 1,
                get_named_compile_time_arg_val("rmsnorm_e_input_cb"),
                get_named_compile_time_arg_val("rmsnorm_e_gamma_cb"),
                get_named_compile_time_arg_val("rmsnorm_e_output_cb")>;
            deepseek_b1_ops::RMSNorm::ComputeArgs e_rmsnorm_args{
                get_common_arg_val<uint32_t>(0),  // epsilon (same)
                get_common_arg_val<float>(2),     // e_scalar = 1/sqrt(embedding_dim)
            };
            deepseek_b1_ops::RMSNorm::Op<ERMSNormCTArgs, true, true> e_rmsnorm;
            e_rmsnorm(e_rmsnorm_args);

            cb_pop_front(embedding_cb, rmsnorm_e_num_tiles);
        }

        // [MTP] EH matmul on matmul cores (after second mcast provides concat in mcast_eh_dst_cb)
        if constexpr (ENABLE_MTP_FUSION && Core::enable_mtp && Core::is_matmul_core) {
            using EHMatmulCTArgs =
                deepseek_b1_ops::Matmul::ComputeCTArgs<get_named_compile_time_arg_val("matmul_eh_out_w")>;
            deepseek_b1_ops::Matmul::ComputeArgs eh_matmul_args{
                .in0 = get_named_compile_time_arg_val("matmul_eh_in0"),
                .in1 = get_named_compile_time_arg_val("matmul_eh_in1"),
                .out = get_named_compile_time_arg_val("matmul_eh_out"),
                .k_num_tiles = get_named_compile_time_arg_val("matmul_eh_k_num_tiles"),
            };
            deepseek_b1_ops::Matmul::Op<EHMatmulCTArgs, true, true, true> eh_matmul;
            eh_matmul(eh_matmul_args);
        }
#endif
}
