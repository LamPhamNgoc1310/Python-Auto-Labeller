import sys
import json
from multiprocessing import freeze_support
import TrainModel

if __name__ == "__main__":
    freeze_support()

    if len(sys.argv) < 5:
        print("Missing required arguments for train_wrapper.")
        sys.exit(1)

    model_pt = sys.argv[1]
    task_data = json.loads(sys.argv[2])
    params = json.loads(sys.argv[3])
    split_ratio = float(sys.argv[4])

    TrainModel.run_training_process(model_pt, task_data, params, split_ratio)