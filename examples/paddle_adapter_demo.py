from adapters.paddle import PaddleAttackAdapter, PaddleDefenseAdapter
from config import Config


def main():
    config = Config().from_yaml("config.yaml")
    print("Loaded config.")

    attack_adapter = PaddleAttackAdapter(config)
    defense_adapter = PaddleDefenseAdapter(config)

    print("Poison attack:", type(attack_adapter.poison_attack).__name__ if attack_adapter.poison_attack else "None")
    print("Defense:", type(defense_adapter.defense_manager.defense).__name__)
    print("MIA attack:", type(attack_adapter.mia_attack).__name__ if attack_adapter.mia_attack else "None")

    print("This is a lightweight demo. To use it with Paddle:")
    print("1. Build/obtain Paddle model.state_dict() objects.")
    print("2. Call `PaddleAttackAdapter.poison_model(...)` on malicious updates.")
    print("3. Call `PaddleDefenseAdapter.aggregate(...)` on all client updates.")
    print("4. Save attack traces, then call `PaddleAttackAdapter.infer(...)` for MIA.")


if __name__ == "__main__":
    main()
