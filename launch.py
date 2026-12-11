import argparse

import modal

#python launch.py                                        fog_416, standard augmentation, seed 42, 30 epochs
#python launch.py --seeds 42,43,44 --epochs 60
#python launch.py --aug none                             no augmentation
#python launch.py --dataset combined                     fog_416 + the XWOD bad weather images
#python launch.py --dataset combined --sampling rare --aug fog,sensor,geom,color,haze,wsensor
# optional augmentation groups: color (brightness, contrast, saturation, gamma, colour cast), haze (dust and smoke colours for the fog, needs fog), wsensor (sensor effects on the XWOD images)
parser = argparse.ArgumentParser()
parser.add_argument("--seeds", default="42")
parser.add_argument("--aug", default="fog,sensor,geom")
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--dataset", default="fog_416", choices=["fog_416", "combined"])
parser.add_argument("--sampling", default="none", choices=["none", "rare"])
args = parser.parse_args()

f = modal.Function.from_name("SpaGate-YOLO", "run")
call = f.spawn(args.seeds, args.aug, args.epochs, args.dataset, args.sampling)
print("started", call.object_id, vars(args))