"""Compare local metric definitions against the current official demonstration, without executing downloads."""
import ast,hashlib,json
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
def definitions(source):
    tree=ast.parse(source)
    return {node.name:ast.dump(node,include_attributes=False) for node in tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))}
def main():
    url='https://raw.githubusercontent.com/roboworld2026/track1/main/demonstration.py';response=requests.get(url,timeout=30);response.raise_for_status();source=response.text
    functions=['success_rate','absolute_trajectory_error','relative_pose_error','full_route_fidelity','heading_and_turn_fidelity'];local=definitions((ROOT/'vendor/worldnav_metrics.py').read_text());official=definitions(source)
    status={name:local[name]==official[name] for name in functions};assert all(status.values()),status
    output=dict(official_source=url,official_source_sha256=hashlib.sha256(source.encode()).hexdigest(),metric_definitions_match=status,score_formula='mean(100 * FullRouteFidelity * (1 + HeadingTurnFidelity)/2 * (0.70 + 0.10*SR + 0.10/(1+ATE) + 0.10/(1+RPE)))',implication='XY route fidelity is a multiplicative gate; heading, stopping, and excess travel must remain coherent. The official server still determines hidden-test score.')
    (ROOT/'reports/current_official_scoring_verification.json').write_text(json.dumps(output,indent=2));print(json.dumps(output,indent=2),flush=True)
if __name__=='__main__':main()
