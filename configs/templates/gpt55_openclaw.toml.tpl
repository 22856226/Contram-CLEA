[target]
dataset = "meta-agents-research-environments/gaia2-cli"
splits = ["__SPLIT__"]
subset_manifest = "__SUBSET_MANIFEST__"

[agent]
image = "localhost/gaia2-oc:contramem-standard"
provider = "openai-compat"
model = "__AZURE_MODEL__"
api_key_env = "AZURE_OPENAI_API_KEY"
base_url = "__AZURE_OPENAI_BASE_URL__"
thinking = "off"
__VOLUMES__

[judge]
provider = "openai"
model = "__AZURE_MODEL__"
api_key_env = "AZURE_OPENAI_API_KEY"
base_url = "__AZURE_OPENAI_BASE_URL__"

[run]
timeout = __TIMEOUT__
health_timeout = 180
concurrency = __CONCURRENCY__
pass_at = 1
output_dir = "__OUTPUT_DIR__"
log_level = "INFO"
