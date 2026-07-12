import yaml

env_dict = {}
with open('.env', 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith('#'): continue
        if '=' in line:
            k, v = line.split('=', 1)
            # Remove inline comments like " # comment"
            if ' #' in v:
                v = v.split(' #')[0]
            v = v.strip().strip('"').strip("'")
            env_dict[k.strip()] = v

with open('cloud_run_env.yaml', 'w', encoding='utf-8') as f:
    yaml.dump(env_dict, f, default_flow_style=False)

print("Created cloud_run_env.yaml")
