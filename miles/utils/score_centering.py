"""Configuration contracts for token and sequence score centering."""

import math
import os
from argparse import Namespace

from miles.utils.args.configs.algo import AlgoConfig
from miles.utils.rollout_topk_logprobs import validate_rollout_topk_logprobs_sampling


def validate_score_centering_args(args: Namespace) -> None:
    sequence_masking = args.score_centering_is == "seq_mis"
    if sequence_masking and args.loss_type != "score_centering":
        raise ValueError("--score-centering-is seq_mis requires --loss-type score_centering")
    if not sequence_masking and (
        args.score_centering_seq_mis_low != AlgoConfig.model_fields["score_centering_seq_mis_low"].default
        or args.score_centering_seq_mis_high != AlgoConfig.model_fields["score_centering_seq_mis_high"].default
    ):
        raise ValueError("Custom sequence MIS bounds require --score-centering-is seq_mis")
    if args.loss_type != "score_centering":
        return
    if args.advantage_estimator not in ("grpo", "gspo"):
        raise ValueError("Score centering requires --advantage-estimator grpo or gspo")
    if args.advantage_estimator == "gspo" and not sequence_masking:
        raise ValueError("Score centering with --advantage-estimator gspo requires --score-centering-is seq_mis")
    if sequence_masking:
        if args.rollout_max_response_len is None or args.rollout_max_response_len <= 0:
            raise ValueError("--score-centering-is seq_mis requires a positive --rollout-max-response-len")
        if not 0 < args.score_centering_seq_mis_low <= 1:
            raise ValueError("--score-centering-seq-mis-low must be in (0, 1]")
        if not math.isfinite(args.score_centering_seq_mis_high) or args.score_centering_seq_mis_high < 1:
            raise ValueError("--score-centering-seq-mis-high must be finite and >= 1")
    if args.rollout_top_logprobs_num <= 0:
        raise ValueError("Score centering requires a positive --rollout-top-logprobs-num")
    if not math.isfinite(args.score_centering_tis_clip) or args.score_centering_tis_clip <= 0:
        raise ValueError("--score-centering-tis-clip must be finite and positive")
    low, high = args.score_centering_mis_low, args.score_centering_mis_high
    if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
        raise ValueError("Score-centering MIS bounds must be finite with 0 < low <= high")
    validate_rollout_topk_logprobs_sampling(
        {"top_k": args.rollout_top_k},
        temperature=args.rollout_temperature,
        candidate_count=args.rollout_top_logprobs_num,
    )
    incompatible = {
        "use_tis": "use --score-centering-is instead",
        "custom_tis_function_path": "only the built-in score-centering TIS/MIS weights are supported",
        "use_opsm": "sequence masking changes the score-centering estimator",
        "true_on_policy_mode": "score centering uses float32 probability arithmetic",
        "recompute_logprobs_via_prefill": "sampler probabilities must be recorded at generation time",
        "custom_pg_loss_reducer_function_path": "use the standard token/sample reducer",
        "multi_lora": "per-sample Tinker losses bypass the score-centering loss",
        "use_opd": "distillation composition is not supported",
        "custom_convert_samples_to_train_data_path": "custom converters skip rollout top-k logprobs validation",
    }
    for option, reason in incompatible.items():
        if getattr(
            args, option
        ):  # config-access-exempt: option is selected from the required compatibility field names
            raise ValueError(f"Score centering is incompatible with --{option.replace('_', '-')}: {reason}")
    speculative = args.sglang_speculative_algorithm
    if speculative and speculative.upper() != "DFLASH":
        raise ValueError(
            f"Score centering is incompatible with --sglang-speculative-algorithm {speculative}: "
            "only DFLASH's candidate log-probs are verified"
        )
    if speculative and (
        args.sglang_speculative_accept_threshold_single != 1.0 or args.sglang_speculative_accept_threshold_acc != 1.0
    ):
        raise ValueError(
            "Score centering with DFLASH requires --sglang-speculative-accept-threshold-single and "
            "--sglang-speculative-accept-threshold-acc of 1.0: lower thresholds accept draft tokens the target would not sample"
        )
    if os.environ.get("SGLANG_RETURN_ORIGINAL_LOGPROB", "").lower() in ("1", "true"):
        raise ValueError("Score centering requires SGLANG_RETURN_ORIGINAL_LOGPROB=0 on rollout servers")
