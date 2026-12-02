"""Run one task through the minimal harness and render its video."""
import argparse, json, os
from libero.libero.envs import OffScreenRenderEnv
from harness.agent import Harness
from harness.render import Video
from harness.tasks import TASKS, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='cream_cheese_in_bowl')
    ap.add_argument('--perception', default='noisy')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    ap.add_argument('--attempts', type=int, default=10)
    ap.add_argument('--control', default='osc', choices=['osc', 'joint'])
    ap.add_argument('--budget', type=float, default=0)
    ap.add_argument('--out-dir', default='harness/out/llm_run')
    args = ap.parse_args()
    cfg = dict(TASKS[args.task]); cfg['name'] = args.task
    bddl = path(args.task)
    env = OffScreenRenderEnv(bddl_file_name=bddl,
                             controller=('JOINT_POSITION' if args.control == 'joint' else 'OSC_POSE'), camera_names=['agentview', 'robot0_eye_in_hand'],
                             camera_heights=512, camera_widths=512,
                             camera_depths=True, camera_segmentations='instance')
    out = args.out or f'{args.out_dir}/{args.task}.mp4'
    video = Video(out, fps=20)
    h = Harness(env, video, task=cfg, perception=args.perception, seed=args.seed,
                max_attempts=args.attempts, time_budget=args.budget, out_dir=args.out_dir,
                control=args.control)
    res = h.run()
    video.close()
    env.close()
    print(json.dumps({'task': args.task, 'video': out, 'frames': video.n, **res}))


if __name__ == '__main__':
    main()
