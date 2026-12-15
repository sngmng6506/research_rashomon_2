# Running the LLM pilot on your own machine

The cloud workspace cannot reach GBCloud, so run the pilot locally.

```powershell
git clone https://github.com/sngmng6506/research_rashomon_2
cd research_rashomon_2
python -m pip install numpy
python -m unittest tests.test_nam tests.test_core
$env:LLM_BASE_URL = "https://<GBCloud OpenAI-compatible base>/v1"
$secret = Read-Host "GBCloud API Key" -AsSecureString
$env:LLM_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
# check the model id the provider expects (edit protocol/llm_g1_dev.json "model" if different)
python -c "import os,json,urllib.request as u;print(json.load(u.urlopen(u.Request(os.environ['LLM_BASE_URL']+'/models',headers={'Authorization':'Bearer '+os.environ['LLM_API_KEY']})))['data'][:20])"
python run_nam.py --protocol protocol/llm_g1_dev.json --out results/llm_g1_dev --jobs 4
```

Then commit `results/llm_g1_dev` (logs contain prompts and responses, never the key) or upload the folder.
