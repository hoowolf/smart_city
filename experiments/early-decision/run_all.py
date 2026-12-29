"""From repository root: python -X utf8 experiments/early-decision/run_all.py"""
import study
import context
import timing
import evaluate
import checks

if __name__=='__main__':
    study.screen()
    context.screen()
    timing.screen()
    evaluate.run()
    checks.run()
