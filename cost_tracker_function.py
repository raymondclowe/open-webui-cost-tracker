"""
title: Cost Tracker for Open WebUI
description: This function is designed to manage and calculate the costs associated with user interactions and model usage in a Open WebUI.
author: bgeneto
author_url: https://github.com/bgeneto/open-webui-cost-tracker
funding_url: https://github.com/open-webui
version: 0.3.1K
license: MIT
requirements: requests, tiktoken, cachetools, pydantic
environment_variables:
disclaimer: This function is provided as is without any guarantees.
            It is your responsibility to ensure that the function meets your requirements.
            All metrics and costs are approximate and may vary depending on the model and the usage.
"""

import hashlib
import json
import os
import time
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from threading import Lock
from typing import Any, Awaitable, Callable, Optional

import requests
import tiktoken
from cachetools import TTLCache, cached
from open_webui.utils.misc import get_last_assistant_message, get_messages_content
from pydantic import BaseModel, Field
from rapidfuzz import fuzz


class Config:
    DATA_DIR = "data"
    CACHE_DIR = os.path.join(DATA_DIR, ".cache")
    USER_COST_FILE = os.path.join(
        DATA_DIR, f"costs-{datetime.now().year:04d}-{datetime.now().month:02d}.json"
    )
    CACHE_TTL = 432000  # try to keep model pricing json file for 5 days in the cache.
    CACHE_MAXSIZE = 16
    DECIMALS = "0.00000001"
    DEBUG_PREFIX = "DEBUG:    " + __name__.upper() + " -"
    INFO_PREFIX = "INFO:     " + __name__.upper() + " -"
    DEBUG = False


# Initialize cache
cache = TTLCache(maxsize=Config.CACHE_MAXSIZE, ttl=Config.CACHE_TTL)


def get_encoding(model):
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        if Config.DEBUG:
            print(
                f"{Config.DEBUG_PREFIX} Encoding for model {model} not found. Using cl100k_base for computing tokens."
            )
        return tiktoken.get_encoding("cl100k_base")


class UserCostManager:
    def __init__(self, cost_file_path):
        self.cost_file_path = cost_file_path
        self._ensure_cost_file_exists()

    def _ensure_cost_file_exists(self):
        if not os.path.exists(self.cost_file_path):
            with open(self.cost_file_path, "w", encoding="UTF-8") as cost_file:
                json.dump({}, cost_file)

    def _read_costs(self):
        with open(self.cost_file_path, "r", encoding="UTF-8") as cost_file:
            return json.load(cost_file)

    def _write_costs(self, costs):
        with open(self.cost_file_path, "w", encoding="UTF-8") as cost_file:
            json.dump(costs, cost_file, indent=4)

    def update_user_cost(
        self,
        user_email: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        total_cost: Decimal,
    ):
        costs = self._read_costs()
        timestamp = datetime.now().isoformat()

        # Ensure costs is a list
        if not isinstance(costs, list):
            costs = []

        # Add new usage record directly to list
        costs.append(
            {
                "user": user_email,
                "model": model,
                "timestamp": timestamp,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_cost": str(total_cost),
            }
        )

        self._write_costs(costs)


class ModelCostManager:
    _best_match_cache = {}

    def __init__(self, cache_dir=Config.CACHE_DIR):
        self.cache_dir = cache_dir
        self.lock = Lock()
        self.url = "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
        self.cache_file_path = self._get_cache_filename()
        self._ensure_cache_dir()

    def _ensure_cache_dir(self):
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)

    def _get_cache_filename(self):
        cache_file_name = hashlib.sha256(self.url.encode()).hexdigest() + ".json"
        return os.path.normpath(os.path.join(self.cache_dir, cache_file_name))

    def _is_cache_valid(self, cache_file_path):
        cache_file_mtime = os.path.getmtime(cache_file_path)
        return time.time() - cache_file_mtime < cache.ttl

    @cached(cache=cache)
    def get_cost_data(self):
        """
        Fetches a JSON file from a URL and stores it in cache.

        This method attempts to retrieve a JSON file from the specified URL. To optimize performance and reduce
        network requests, it caches the JSON data locally. If the cached data is available and still valid,
        it returns the cached data instead of making a new network request. If the cached data is not available
        or has expired, it fetches the data from the URL, caches it, and then returns it.

        Returns:
            dict: The JSON data retrieved from the URL or the cache.

        Raises:
            requests.RequestException: If the network request fails and no valid cache is available.
        """

        with self.lock:
            if os.path.exists(self.cache_file_path) and self._is_cache_valid(
                self.cache_file_path
            ):
                with open(self.cache_file_path, "r", encoding="UTF-8") as cache_file:
                    if Config.DEBUG:
                        print(
                            f"{Config.DEBUG_PREFIX} Reading costs json file from disk!"
                        )
                    return json.load(cache_file)
        try:
            if Config.DEBUG:
                print(f"{Config.DEBUG_PREFIX} Downloading model costs json file!")
            response = requests.get(self.url)
            response.raise_for_status()
            data = response.json()

            # backup existing cache file
            try:
                if os.path.exists(self.cache_file_path):
                    os.rename(self.cache_file_path, self.cache_file_path + ".bkp")
            except Exception as e:
                print(f"**ERROR: Failed to backup costs json file. Error: {e}")

            with self.lock:
                with open(self.cache_file_path, "w", encoding="UTF-8") as cache_file:
                    if Config.DEBUG:
                        print(f"{Config.DEBUG_PREFIX} Writing costs to json file!")
                    json.dump(data, cache_file)

            return data
        except Exception as e:
            print(
                f"**ERROR: Failed to download or write to costs json file. Using old cached file if available. Error: {e}"
            )
            with self.lock:
                if os.path.exists(self.cache_file_path + ".bkp"):
                    with open(
                        self.cache_file_path + ".bkp", "r", encoding="UTF-8"
                    ) as cache_file:
                        if Config.DEBUG:
                            print(
                                f"{Config.DEBUG_PREFIX} Reading costs json file from backup!"
                            )
                        return json.load(cache_file)
                else:
                    raise e

    def levenshtein_distance(self, s1, s2):
        m, n = len(s1), len(s2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                cost = 0 if s1[i - 1] == s2[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost
                )

        return dp[m][n]

    def _find_best_match(self, query: str, json_data) -> str:
        # Exact match search
        query_lower = query.lower()
        keys_lower = {key.lower(): key for key in json_data.keys()}

        # Try exact match, then prefix match (for date/variant suffixes)
        if query_lower in keys_lower:
            return keys_lower[query_lower]
        for key in keys_lower:
            if query_lower.startswith(key):
                return keys_lower[key]
        for key in keys_lower:
            if key.startswith(query_lower):
                return keys_lower[key]

        # If no exact/prefix match is found, try fuzzy partial matching
        start = time.time()
        partial_ratios = [(fuzz.ratio(key, query_lower), key) for key in keys_lower]
        best_match, best_key = max(partial_ratios, key=lambda x: x[0])
        end = time.time()
        if Config.DEBUG:
            print(
                f"{Config.DEBUG_PREFIX} Best fuzzy match for query '{query}' is '{best_key}' with ratio {best_match:.1f} in {end - start:.4f} seconds"
            )
        if best_match >= 79:
            return best_key

        # Fallback to Levenshtein distance matching as a last resort
        threshold_ratio = 0.6 if len(query) < 15 else 0.3
        min_distance = float("inf")
        best_match = None
        threshold = round(len(query) * threshold_ratio)

        start = time.time()
        distances = (self.levenshtein_distance(query_lower, key) for key in keys_lower)
        for key, dist in zip(keys_lower.values(), distances):
            if dist < min_distance:
                min_distance = dist
                best_match = key
            if dist < 2:  # Early termination for (almost) exact match
                return key
        end = time.time()
        if Config.DEBUG:
            print(
                f"{Config.DEBUG_PREFIX} Levenshtein min. distance was {min_distance}. Search took {end - start:.3f} seconds"
            )

        if min_distance <= threshold:
            return best_match

        # Final fallback: try fuzz.partial_ratio
        start = time.time()
        partial_ratios = [
            (fuzz.partial_ratio(key, query_lower), key) for key in keys_lower
        ]
        best_ratio, best_key = max(partial_ratios, key=lambda x: x[0])
        end = time.time()
        if Config.DEBUG:
            print(
                f"{Config.DEBUG_PREFIX} Best partial ratio match for query '{query}' is '{best_key}' with ratio {best_ratio:.1f} in {end - start:.4f} seconds"
            )
        if best_ratio >= 80:  # Threshold for partial ratio
            return best_key

        return None

    def get_model_data(self, model):
        json_data = self.get_cost_data()

        if model in ModelCostManager._best_match_cache:
            if Config.DEBUG:
                print(
                    f"{Config.DEBUG_PREFIX} Using cached costs for model named '{model}'"
                )
            best_match = ModelCostManager._best_match_cache[model]
        else:
            if Config.DEBUG:
                print(
                    f"{Config.DEBUG_PREFIX} Searching best match in costs file for model named '{model}'"
                )
            best_match = self._find_best_match(model, json_data)
            ModelCostManager._best_match_cache[model] = best_match

        if best_match is None:
            return {}

        if Config.DEBUG:
            print(f"{Config.DEBUG_PREFIX} Using costs from '{best_match}'")

        return json_data.get(best_match, {})


class CostCalculator:
    def __init__(
        self, user_cost_manager: UserCostManager, model_cost_manager: ModelCostManager
    ):
        self.model_cost_manager = model_cost_manager
        self.user_cost_manager = user_cost_manager

    def calculate_costs(
        self, model: str, input_tokens: int, output_tokens: int, compensation: float,
        input_images: int = 0, output_images: int = 0, extra_payload: Optional[dict] = None
    ) -> Decimal:
        print(f"**COST_DEBUG: calculate_costs called with model={model}, input_tokens={input_tokens}, output_tokens={output_tokens}, output_images={output_images}")
        print(f"**COST_DEBUG: extra_payload={extra_payload}")
        
        # Use output_images from payload if available
        if extra_payload and isinstance(extra_payload, dict):
            if "num_media_completion" in extra_payload:
                try:
                    output_images = int(extra_payload.get("num_media_completion", 0))
                    print(f"**COST_DEBUG: Set output_images from payload to {output_images}")
                except Exception as e:
                    print(f"**COST_DEBUG: Failed to parse num_media_completion: {e}")
                    output_images = 0

        # If payload didn't set images but user enabled fallback, we may have valves information from filter
        # NOTE: We can't access self.valves here; the outlet sets extra_payload according to valves. So if we want
        # to honor filter-specific valves, ensure outlet added num_media_completion to extra_payload before calling.

        model_pricing_data = self.model_cost_manager.get_model_data(model)
        if not model_pricing_data:
            print(f"{Config.INFO_PREFIX} Model '{model}' not found in costs json file!")
        else:
            print(f"**COST_DEBUG: Found pricing data for model: {list(model_pricing_data.keys())}")

        model_lower = model.lower() if model else ""
        is_openrouter_gemini_image = "gemini-3-pro-image-preview" in model_lower
        print(f"**COST_DEBUG: model_lower={model_lower}, is_openrouter_gemini_image={is_openrouter_gemini_image}")

        # For openrouter Gemini image models, use special pricing
        if is_openrouter_gemini_image:
            # Token costs (always present for text)
            input_cost_per_token = Decimal(str(model_pricing_data.get("input_cost_per_token", 0)))
            output_cost_per_token = Decimal(str(model_pricing_data.get("output_cost_per_token", 0)))
            token_cost = (input_tokens * input_cost_per_token) + (output_tokens * output_cost_per_token)
            print(f"**COST_DEBUG: Token costs - input_cost_per_token={input_cost_per_token}, output_cost_per_token={output_cost_per_token}, token_cost={token_cost}")
            
            # Image generation cost (only when images are generated)
            image_cost = Decimal(0)
            if output_images > 0:
                output_cost_per_image = Decimal(str(model_pricing_data.get("output_cost_per_image", 0)))
                image_cost = output_images * output_cost_per_image
                print(f"**COST_DEBUG: Image costs - output_cost_per_image={output_cost_per_image}, output_images={output_images}, image_cost={image_cost}")
            else:
                print(f"**COST_DEBUG: No images generated (output_images={output_images})")
            
            total_cost = Decimal(float(compensation)) * (token_cost + image_cost)
            total_cost = total_cost.quantize(Decimal(Config.DECIMALS), rounding=ROUND_HALF_UP)
            print(f"**COST_DEBUG: Final total_cost={total_cost} (token_cost={token_cost} + image_cost={image_cost}, compensation={compensation})")
            return total_cost

        # Otherwise, use all cost fields
        input_cost_per_token = Decimal(str(model_pricing_data.get("input_cost_per_token", 0)))
        output_cost_per_token = Decimal(str(model_pricing_data.get("output_cost_per_token", 0)))
        input_cost = input_tokens * input_cost_per_token
        output_cost = output_tokens * output_cost_per_token

        input_cost_per_image = Decimal(str(model_pricing_data.get("input_cost_per_image", 0)))
        output_cost_per_image = Decimal(str(model_pricing_data.get("output_cost_per_image", 0)))
        input_image_cost = input_images * input_cost_per_image
        output_image_cost = output_images * output_cost_per_image

        input_cost_per_image_token = Decimal(str(model_pricing_data.get("input_cost_per_image_token", 0)))
        output_cost_per_image_token = Decimal(str(model_pricing_data.get("output_cost_per_image_token", 0)))
        input_image_token_cost = input_tokens * input_cost_per_image_token
        output_image_token_cost = output_tokens * output_cost_per_image_token

        total_cost = (
            input_cost + output_cost
            + input_image_cost + output_image_cost
            + input_image_token_cost + output_image_token_cost
        )
        total_cost = Decimal(float(compensation)) * total_cost
        total_cost = total_cost.quantize(Decimal(Config.DECIMALS), rounding=ROUND_HALF_UP)
        return total_cost


class Filter:
    class Valves(BaseModel):
        priority: int = Field(default=15, description="Priority level")
        compensation: float = Field(
            default=1.0, description="Compensation for price calculation (percent)"
        )
        elapsed_time: bool = Field(default=True, description="Display the elapsed time")
        number_of_tokens: bool = Field(
            default=True, description="Display total number of tokens"
        )
        tokens_per_sec: bool = Field(
            default=True, description="Display tokens per second metric"
        )
        debug: bool = Field(default=False, description="Display debugging messages")
        # When the response metadata isn't available to determine number of generated images,
        # use an optional fallback. If None -> behavior is: if model supports image_generation set to 1, else 0.
        assume_image_count: Optional[int] = Field(
            default=None,
            description="Fallback image count when the response doesn't include num_media_completion",
        )
        # When true: if the workspace/model has `image_generation` capability, but no num_media_completion
        # is found in the response, then the fallback will be used.
        use_assume_image_count: bool = Field(
            default=False,
            description="Enable fallback image count when response metadata is missing",
        )
        pass

    def __init__(self):
        self.valves = self.Valves()
        Config.DEBUG = self.valves.debug
        self.model_cost_manager = ModelCostManager()
        self.user_cost_manager = UserCostManager(Config.USER_COST_FILE)
        self.cost_calculator = CostCalculator(
            self.user_cost_manager, self.model_cost_manager
        )
        self.start_time = None
        self.input_tokens = 0
        pass

    def _sanitize_model_name(self, name: str) -> str:
        """Sanitize model name by removing prefixes and suffixes

        Args:
            name (str): model name

        Returns:
            str: sanitized model name
        """
        prefixes = [
            "openrouter/google/",
            "openrouter/",
            "vertex_ai/",
            "gemini/",
            "google_genai/",
            "openai/",
            "github/",
            "deepseek/",
            "ai-studio/",
            "google/",
        ]
        suffixes = ["-tuned"]
        # remove prefixes and suffixes (checking longer prefixes first)
        for prefix in prefixes:
            if name.lower().startswith(prefix.lower()):
                name = name[len(prefix) :]
                break  # Only remove the first matching prefix
        for suffix in suffixes:
            if name.endswith(suffix):
                name = name[: -len(suffix)]
        return name.lower().strip()

    def _remove_roles(self, content):
        # Define the roles to be removed
        roles = ["SYSTEM:", "USER:", "ASSISTANT:", "PROMPT:"]

        # Process each line
        def process_line(line):
            for role in roles:
                if line.startswith(role):
                    return line.split(":", 1)[1].strip()
            return line  # Return the line unchanged if no role matches

        return "\n".join([process_line(line) for line in content.split("\n")])

    def _is_custom_model(self, body: dict) -> bool:
        """
        Custom model olduğunu anlamak için body["model"]'in
        custom prefix'ine bakıyoruz. Gerekirse burayı
        kendi custom işaretinize göre değiştirin.
        """
        model_id = body.get("model", "")
        return model_id.startswith("custom/") or model_id.startswith("custom:")

    def _get_model(self, body: dict, model_obj: Optional[dict] = None) -> Optional[str]:
        """
        Extract the actual model name, checking base_model_id first for custom/workspace models.
        """
        # 1) Always check if model_obj has base_model_id (for workspace/custom models)
        if model_obj and isinstance(model_obj, dict):
            base = model_obj.get("info", {}).get("base_model_id")
            if base:
                # Remove "OpenRouter -> " prefix if present
                if base.startswith("OpenRouter -> "):
                    base = base[14:]  # len("OpenRouter -> ") = 14
                # Remove leading dot if present
                if base.startswith("."):
                    base = base[1:]
                return self._sanitize_model_name(base)

        # 2) Fall back to body["model"]
        model_id = body.get("model")
        # bazı durumlarda open-webui 'model' parametresini model_obj['params']['model'] içinde geçiyor olabilir:
        if not model_id and model_obj:
            model_id = model_obj.get("params", {}).get("model")

        if model_id:
            return self._sanitize_model_name(model_id)

        return None

    async def inlet(
        self,
        body: dict,
        # __event_emitter__: Callable[[Any], Awaitable[None]] = None,
        __model__: Optional[dict] = None,
        __user__: Optional[dict] = None,
    ) -> dict:

        Config.DEBUG = self.valves.debug
        enc = tiktoken.get_encoding("cl100k_base")
        input_content = self._remove_roles(
            get_messages_content(body["messages"])
        ).strip()
        self.input_tokens = len(enc.encode(input_content))

        # await __event_emitter__(
        #    {
        #        "type": "status",
        #        "data": {
        #            "description": f"Processing {self.input_tokens} input tokens...",
        #            "done": False,
        #        },
        #    }
        # )

        # Store model info for later use in outlet
        self.model_info = __model__

        # add user email to payload in order to track costs
        if __user__:
            if "email" in __user__:
                if Config.DEBUG:
                    print(
                        f"{Config.DEBUG_PREFIX} Adding email to request body: {__user__['email']}"
                    )
                body["user"] = __user__["email"]

        self.start_time = time.time()

        return body

    async def outlet(
        self,
        body: dict,
        # __event_emitter__: Callable[[Any], Awaitable[None]],
        model: Optional[dict] = None,
        user: Optional[dict] = None,
    ) -> dict:
        # --- 1) Süreyi al ---
        end_time = time.time()
        elapsed = end_time - self.start_time

        # --- 2) "Computing number of output tokens..." durumu ---
        # await __event_emitter__(
        #    {
        #        "type": "status",
        #        "data": {
        #            "description": "Computing number of output tokens...",
        #            "done": False,
        #        },
        #    }
        # )

        # --- 3) Model kimliğini belirle ve output token sayısını hesapla ---
        model_obj = model or getattr(self, "model_info", None)
        
        print(f"**COST_DEBUG: outlet called")
        print(f"**COST_DEBUG: body keys: {list(body.keys())}")
        print(f"**COST_DEBUG: model param type: {type(model)}")
        print(f"**COST_DEBUG: model_obj type: {type(model_obj)}")
        
        if model_obj:
            print(f"**COST_DEBUG: model_obj keys: {list(model_obj.keys()) if isinstance(model_obj, dict) else 'not a dict'}")
            if isinstance(model_obj, dict):
                print(f"**COST_DEBUG: model_obj.get('id'): {model_obj.get('id')}")
                print(f"**COST_DEBUG: model_obj.get('name'): {model_obj.get('name')}")
                print(f"**COST_DEBUG: model_obj.get('info'): {model_obj.get('info')}")
                print(f"**COST_DEBUG: model_obj.get('params'): {model_obj.get('params')}")
        
        model_id = self._get_model(body, model_obj)
        enc = tiktoken.get_encoding("cl100k_base")
        
        last_msg = get_last_assistant_message(body["messages"])
        print(f"**COST_DEBUG: last_msg type: {type(last_msg)}")
        if isinstance(last_msg, dict):
            print(f"**COST_DEBUG: last_msg keys: {list(last_msg.keys())}")
        
        output_tokens = len(enc.encode(last_msg if isinstance(last_msg, str) else str(last_msg)))

        print(f"**COST_DEBUG: model_id={model_id}, input_tokens={self.input_tokens}, output_tokens={output_tokens}")
        
        # Extract extra payload from body for image generation data
        extra_payload = {}
        
        # Check the last assistant message for images
        output_images = 0
        if body.get("messages"):
            for msg in reversed(body["messages"]):
                if msg.get("role") == "assistant":
                    print(f"**COST_DEBUG: Checking assistant message: {list(msg.keys())}")
                    
                    # Check if message has images in content
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        # Content is array of parts (text and images)
                        print(f"**COST_DEBUG: Content is list with {len(content)} parts")
                        for i, part in enumerate(content):
                            if isinstance(part, dict):
                                print(f"**COST_DEBUG: Part {i} keys: {list(part.keys())}")
                                if part.get("type") == "image_url" or "image_url" in part:
                                    output_images += 1
                                    print(f"**COST_DEBUG: Found image in message content part {i} (list format)")
                    elif isinstance(content, str):
                        # Count image markdown or data URLs in text
                        import re
                        print(f"**COST_DEBUG: Content is string, length: {len(content)}")
                        # Show first 500 chars to see format
                        print(f"**COST_DEBUG: Content preview: {content[:500]}")
                        image_patterns = [
                            r'!\[.*?\]\(data:image',  # Markdown image with data URL
                            r'!\[.*?\]\(/api/v1/files/',  # Open WebUI file API
                            r'!\[.*?\]\(http.*?\.(?:png|jpg|jpeg|gif|webp)',  # Markdown image with URL
                            r'<img[^>]+src=',  # HTML img tags
                        ]
                        for pattern in image_patterns:
                            matches = re.findall(pattern, content, re.IGNORECASE)
                            if matches:
                                output_images += len(matches)
                                print(f"**COST_DEBUG: Pattern '{pattern}' found {len(matches)} match(es)")
                        if output_images == 0:
                            print(f"**COST_DEBUG: No images found in content with current patterns")
                        else:
                            print(f"**COST_DEBUG: Found {output_images} image(s) in message content (string format)")
                    
                    # Also check for files array
                    if "files" in msg:
                        files = msg.get("files", [])
                        print(f"**COST_DEBUG: Message has files array with {len(files)} file(s)")
                        for file in files:
                            if isinstance(file, dict):
                                file_type = file.get("type", "")
                                print(f"**COST_DEBUG: File type: {file_type}")
                                if file_type.startswith("image/"):
                                    output_images += 1
                                    print(f"**COST_DEBUG: Found image in message files array")
                    break
        
        if output_images > 0:
            extra_payload["num_media_completion"] = output_images
            print(f"**COST_DEBUG: Detected {output_images} generated images from message content")

        # If response metadata isn't available but workspace/model is image-generation capable,
        # and the valve use_assume_image_count is enabled, apply the assume_image_count fallback.
        if (
            extra_payload.get("num_media_completion", 0) == 0
            and self.valves.use_assume_image_count
            and isinstance(model_obj, dict)
        ):
            try:
                # Try to detect if workspace model supports image_generation
                info = model_obj.get("info", {}) if isinstance(model_obj, dict) else {}
                capabilities = info.get("meta", {}).get("capabilities", {})
                supports_images = bool(capabilities.get("image_generation", False))
                if supports_images:
                    if self.valves.assume_image_count is not None:
                        extra_payload["num_media_completion"] = int(self.valves.assume_image_count)
                    else:
                        # Assume 1 image if image generation enabled but no explicit count
                        extra_payload["num_media_completion"] = 1
                    print(f"**COST_DEBUG: Applied valves fallback - assume num_media_completion={extra_payload[\"num_media_completion\"]}")
            except Exception as e:
                print(f"**COST_DEBUG: Unable to apply assume_image_count fallback: {e}")
        
        # Check all possible locations for OpenRouter response data
        for key in body.keys():
            if key not in ['model', 'messages', 'chat_id', 'session_id', 'id']:
                print(f"**COST_DEBUG: Unexpected key '{key}' in body: {body[key]}")
        
        if "usage" in body:
            extra_payload.update(body.get("usage", {}))
            print(f"**COST_DEBUG: Found usage in body: {body.get('usage')}")
        if "metadata" in body:
            extra_payload.update(body.get("metadata", {}))
            print(f"**COST_DEBUG: Found metadata in body: {body.get('metadata')}")
        if "response" in body:
            response_data = body.get("response", {})
            print(f"**COST_DEBUG: Found response in body: {response_data}")
            if isinstance(response_data, dict):
                extra_payload.update(response_data)

        # --- 4) "Computing total costs..." durumu ---
        # await __event_emitter__(
        #    {
        #        "type": "status",
        #        "data": {
        #            "description": "Computing total costs...",
        #            "done": False,
        #        },
        #    }
        # )

        # --- 5) Maliyet hesaplama ---
        total_cost = self.cost_calculator.calculate_costs(
            model_id,
            self.input_tokens,
            output_tokens,
            self.valves.compensation,
            extra_payload=extra_payload,
        )

        # --- 6) Kullanıcı maliyet kaydını güncelle ---
        if user and "email" in user:
            try:
                self.user_cost_manager.update_user_cost(
                    user["email"],
                    model_id,
                    self.input_tokens,
                    output_tokens,
                    total_cost,
                )
            except Exception:
                print("**ERROR: Unable to update user cost file!")
        else:
            print("**ERROR: User email not found!")

        # --- 7) İstatistik dizisini oluştur ---
        total_tokens = self.input_tokens + output_tokens
        tps = total_tokens / max(elapsed, 1e-6)
        stats_parts = []
        if self.valves.elapsed_time:
            stats_parts.append(f"{elapsed:.2f} s")
        if self.valves.tokens_per_sec:
            stats_parts.append(f"{tps:.2f} T/s")
        if self.valves.number_of_tokens:
            stats_parts.append(f"{total_tokens} Tokens")
        # Küçük tutarlar için format
        if float(total_cost) < float(Config.DECIMALS):
            stats_parts.append(f"${total_cost:.2f}")
        else:
            stats_parts.append(f"${total_cost:.6f}")
        stats_str = " | ".join(stats_parts)

        # --- 8) Son assistant mesajına gömme (hem assistant_message hem messages için) ---
        # 8a) assistant_message objesi varsa
        if (
            "assistant_message" in body
            and body["assistant_message"].get("role") == "assistant"
        ):
            m = body["assistant_message"]
            m["content"] = (
                m["content"].rstrip() + f"\n\n---\n**İşlem Ücreti:** {stats_str}"
            )
        else:
            # 8b) fallback olarak messages listesindeki son assistant
            for m in reversed(body.get("messages", [])):
                if m.get("role") == "assistant":
                    m["content"] = (
                        m["content"].rstrip()
                        + f"\n\n---\n**İşlem Ücreti:** {stats_str}"
                    )
                    break

        # --- 9) Son durumu emit et (opsiyonel) ---
        # await __event_emitter__(
        #    {
        #        "type": "status",
        #        "data": {"description": stats_str, "done": True},
        #    }
        # )

        return body
