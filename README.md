# Running Instructions

First, ensure you have installed uv. If not, follow the installation instructions on the page below:

https://docs.astral.sh/uv/guides/install-python/

Next, create a new file named .env in the current directory and add the following content:

```
OPENROUTER_API_KEY=xxx
```

xxx is the API Key you configured on OpenRouter. If you do not use OpenRouter, simply modify the code and replace it with another baseUrl.

After confirming that uv is installed successfully, navigate to the directory where this file is located, then execute the following command to launch it:

```bash
uv run agent.py <directory>
```




