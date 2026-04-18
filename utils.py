import os
import torch
import numpy as np
import onnx


def export_model(
    model,
    export_dir: str = "exported_models",
    model_name: str = "agent",
    export_onnx: bool = True,
    export_pytorch: bool = True,
    onnx_opset_version: int = 11,
    verbose: bool = True,
) -> dict:
    """
    Экспортирует обученную модель в форматы ONNX и/или PyTorch.

    Args:
        model: обученная модель stable-baselines3.
        export_dir: директория для сохранения файлов.
        model_name: базовое имя файла (без расширения).
        export_onnx: экспортировать ли в ONNX.
        export_pytorch: экспортировать ли в PyTorch (.pt).
        onnx_opset_version: версия opset для ONNX.
        verbose: печатать ли информацию о процессе.

    Returns:
        dict с ключами "onnx" и "pytorch", значения — пути к файлам
        или None, если формат не экспортировался.
    """
    os.makedirs(export_dir, exist_ok=True)
    result = {"onnx": None, "pytorch": None}

    policy = model.policy
    policy.set_training_mode(False)

    obs_size = model.observation_space.shape[0]
    dummy_input = torch.zeros(1, obs_size, dtype=torch.float32)

    with torch.no_grad():
        _ = policy.forward(dummy_input, deterministic=True)

    if verbose:
        print(f"Observation size: {obs_size}")
        print(f"Action space: {model.action_space}")

    class PolicyWrapper(torch.nn.Module):
        def __init__(self, sb3_policy):
            super().__init__()
            self.features_extractor = sb3_policy.features_extractor
            self.mlp_extractor = sb3_policy.mlp_extractor
            self.action_net = sb3_policy.action_net

        def forward(self, obs: torch.Tensor) -> tuple:
            features = self.features_extractor(obs)
            latent_pi, _ = self.mlp_extractor(features)
            logits = self.action_net(latent_pi)
            action = torch.argmax(logits, dim=-1)
            return action, logits

    wrapper = PolicyWrapper(policy)
    wrapper.eval()

    with torch.no_grad():
        test_action, test_logits = wrapper(dummy_input)
    if verbose:
        print(f"Test action: {test_action.item()}, logits: {test_logits.numpy()}")

    if export_pytorch:
        pytorch_path = os.path.join(export_dir, f"{model_name}.pt")

        torch.save(
            {
                "model_state_dict": wrapper.state_dict(),
                "obs_size": obs_size,
                "action_space_n": model.action_space.n,
                "policy_class": type(policy).__name__,
            },
            pytorch_path,
        )
        if verbose:
            file_size = os.path.getsize(pytorch_path) / 1024
            print(f"[PyTorch] State dict saved: {pytorch_path} ({file_size:.1f} KB)")

        result["pytorch"] = pytorch_path

    if export_onnx:
        onnx_path = os.path.join(export_dir, f"{model_name}.onnx")

        try:
            torch.onnx.export(
                wrapper,
                dummy_input,
                onnx_path,
                export_params=True,
                opset_version=onnx_opset_version,
                do_constant_folding=True,
                input_names=["observation"],
                output_names=["action", "logits"],
                dynamic_axes={
                    "observation": {0: "batch_size"},
                    "action": {0: "batch_size"},
                    "logits": {0: "batch_size"},
                },
            )

            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)

            if verbose:
                file_size = os.path.getsize(onnx_path) / 1024
                print(f"[ONNX] Model saved and validated: {onnx_path} ({file_size:.1f} KB)")

            try:
                import onnxruntime as ort

                session = ort.InferenceSession(onnx_path)
                ort_inputs = {
                    session.get_inputs()[0].name: dummy_input.numpy()
                }
                ort_outputs = session.run(None, ort_inputs)

                if verbose:
                    print(f"[ONNX] Runtime test — action: {ort_outputs[0]}, logits: {ort_outputs[1]}")

                with torch.no_grad():
                    pt_action, pt_logits = wrapper(dummy_input)

                np.testing.assert_allclose(
                    pt_logits.numpy(), ort_outputs[1], rtol=1e-3, atol=1e-5
                )
                if verbose:
                    print("[ONNX] PyTorch and ONNX Runtime outputs matched")

            except ImportError:
                if verbose:
                    print("[ONNX] onnxruntime not installed — skipping runtime test")

            result["onnx"] = onnx_path

        except ImportError:
            print("[ONNX] ERROR: 'onnx' package not installed. "
                  "Install with: pip install onnx onnxruntime")
        except Exception as e:
            print(f"[ONNX] Export failed: {e}")

    if verbose:
        for fmt, path in result.items():
            status = path if path else "not exported"
            print(f"  {fmt.upper():>8s}: {status}")

    return result


def load_pytorch_model(path: str, device: str = "cpu") -> torch.nn.Module:
    """
    Загружает ранее экспортированную PyTorch-модель (TorchScript traced).

    Args:
        path: путь к .pt файлу (traced).
        device: устройство для загрузки.

    Returns:
        TorchScript модуль, готовый к инференсу.
    """
    model = torch.jit.load(path, map_location=device)
    model.eval()
    return model


def load_onnx_model(path: str):
    """
    Загружает ONNX-модель через onnxruntime.

    Args:
        path: путь к .onnx файлу.

    Returns:
        onnxruntime.InferenceSession.
    """
    import onnxruntime as ort
    session = ort.InferenceSession(path)
    return session
