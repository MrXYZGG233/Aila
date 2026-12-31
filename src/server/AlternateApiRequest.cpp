#include "server/ChatCodec.hpp"

#include "server/ChatCodecInternal.hpp"
#include "server/ServerJson.hpp"

#include <json/json.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace aila::server {
namespace {

using namespace chat_detail;

Json::Value& EnsureObject(Json::Value& value, const std::string& param) {
    if (!value.isObject()) Invalid(param, "Expected a JSON object");
    return value;
}

const Json::Value& RequireObject(const Json::Value& value, const std::string& param) {
    if (!value.isObject()) Invalid(param, "Expected a JSON object");
    return value;
}

std::string RequiredString(const Json::Value& object, const char* field, const std::string& prefix,
                           size_t maxBytes = kProtocolMaxBodyBytes) {
    if (!object.isMember(field) || object[field].isNull()) {
        Invalid(prefix.empty() ? std::string(field) : prefix + "." + field,
                std::string(field) + " is required");
    }
    return String(object[field], prefix.empty() ? std::string(field) : prefix + "." + field,
                  false, maxBytes);
}

void CopyField(const Json::Value& src, Json::Value& dst, const char* field) {
    if (src.isMember(field) && !src[field].isNull()) dst[field] = src[field];
}

bool IsPositiveInteger(const Json::Value& value) {
    if (value.type() != Json::intValue && value.type() != Json::uintValue) return false;
    if (!value.isUInt64()) return false;
    return value.asUInt64() > 0;
}

void AppendTextPart(Json::Value& parts, const std::string& text) {
    Json::Value part(Json::objectValue);
    part["type"] = "text";
    part["text"] = text;
    parts.append(std::move(part));
}

void AppendImagePart(Json::Value& parts, const std::string& uri) {
    Json::Value part(Json::objectValue);
    part["type"] = "image_url";
    Json::Value image(Json::objectValue);
    image["url"] = uri;
    part["image_url"] = std::move(image);
    parts.append(std::move(part));
}

std::string AnthropicImageToDataUri(const Json::Value& block, const std::string& parameter) {
    const auto& source = RequireObject(block["source"], parameter + ".source");
    const auto type = RequiredString(source, "type", parameter + ".source", 32);
    if (type == "base64") {
        const auto mediaType = RequiredString(source, "media_type", parameter + ".source", 128);
        const auto data = RequiredString(source, "data", parameter + ".source", kMaxVisionBodyBytes);
        return "data:" + mediaType + ";base64," + data;
    }
    if (type == "url") {
        return RequiredString(source, "url", parameter + ".source", kMaxVisionBodyBytes);
    }
    Invalid(parameter + ".source.type", "Only base64 and url image sources are supported");
}

std::string AnthropicToolResultContent(const Json::Value& value, const std::string& parameter) {
    if (value.isNull()) return {};
    if (value.isString()) return value.asString();
    if (!value.isArray()) {
        Invalid(parameter, "tool_result content must be a string or an array of text blocks");
    }
    std::string result;
    for (Json::ArrayIndex i = 0; i < value.size(); ++i) {
        const auto& block = value[i];
        const auto prefix = parameter + "[" + std::to_string(i) + "]";
        if (!block.isObject()) Invalid(prefix, "Expected a JSON object");
        const auto type = RequiredString(block, "type", prefix, 32);
        if (type != "text") Invalid(prefix + ".type", "Only text tool_result blocks are supported");
        const auto text = String(block["text"], prefix + ".text", true, kMaxToolArgumentBytes);
        if (!result.empty()) result.push_back('\n');
        result += text;
    }
    return result;
}

std::string AnthropicReasoningOrText(const Json::Value& block, const std::string& field,
                                     const std::string& parameter) {
    return String(block[field], parameter + "." + field, true, kMaxToolArgumentBytes);
}

Json::Value BuildChatToolFromAnthropic(const Json::Value& tool, const std::string& parameter) {
    const auto& obj = RequireObject(tool, parameter);
    if (obj.isMember("type") && obj["type"].isString() && obj["type"].asString() != "custom") {
        throw ApiError(400, "unsupported_parameter",
                       "Only custom Anthropic tools are supported", parameter + ".type");
    }
    Json::Value out(Json::objectValue);
    out["type"] = "function";
    Json::Value fn(Json::objectValue);
    fn["name"] = RequiredString(obj, "name", parameter, kMaxIdentifierBytes);
    if (obj.isMember("description") && !obj["description"].isNull()) {
        fn["description"] = String(obj["description"], parameter + ".description", true,
                                   kMaxToolDescriptionBytes);
    }
    if (obj.isMember("input_schema") && !obj["input_schema"].isNull()) {
        const auto& schema = obj["input_schema"];
        if (!schema.isObject()) Invalid(parameter + ".input_schema", "Expected a JSON object");
        fn["parameters"] = schema;
    } else {
        fn["parameters"] = Json::Value(Json::objectValue);
    }
    out["function"] = std::move(fn);
    return out;
}

Json::Value TranslateAnthropicToolChoice(const Json::Value& choice, Json::Value& out,
                                         const std::string& parameter) {
    if (choice.isString()) {
        const auto text = choice.asString();
        if (text == "auto" || text == "none") {
            out["tool_choice"] = text;
            return {};
        }
        if (text == "any" || text == "required") {
            out["tool_choice"] = "required";
            return {};
        }
        Invalid(parameter, "Expected auto, any, none, or a tool choice object");
    }
    const auto& obj = RequireObject(choice, parameter);
    const auto type = RequiredString(obj, "type", parameter, 32);
    if (obj.isMember("disable_parallel_tool_use") && !obj["disable_parallel_tool_use"].isNull()) {
        if (!obj["disable_parallel_tool_use"].isBool()) {
            Invalid(parameter + ".disable_parallel_tool_use", "Expected a boolean");
        }
        if (obj["disable_parallel_tool_use"].asBool()) out["parallel_tool_calls"] = false;
    }
    if (type == "auto") {
        out["tool_choice"] = "auto";
    } else if (type == "any") {
        out["tool_choice"] = "required";
    } else if (type == "none") {
        out["tool_choice"] = "none";
    } else if (type == "tool") {
        Json::Value mapped(Json::objectValue);
        mapped["type"] = "function";
        Json::Value fn(Json::objectValue);
        fn["name"] = RequiredString(obj, "name", parameter, kMaxIdentifierBytes);
        mapped["function"] = std::move(fn);
        out["tool_choice"] = std::move(mapped);
    } else {
        Invalid(parameter + ".type", "Only auto, any, none, and tool choices are supported");
    }
    return {};
}

Json::Value TranslateResponsesToolChoice(const Json::Value& choice, Json::Value& out,
                                         const std::string& parameter) {
    if (choice.isString()) {
        const auto text = choice.asString();
        if (text == "auto" || text == "none" || text == "required") {
            out["tool_choice"] = text;
            return {};
        }
        Invalid(parameter, "Expected auto, none, required, or a tool choice object");
    }
    const auto& obj = RequireObject(choice, parameter);
    const auto type = RequiredString(obj, "type", parameter, 32);
    if (type == "function") {
        std::string name;
        if (obj.isMember("name") && obj["name"].isString()) {
            name = Identifier(obj["name"], parameter + ".name");
        } else if (obj.isMember("function") && obj["function"].isObject()) {
            name = Identifier(obj["function"]["name"], parameter + ".function.name");
        } else {
            Invalid(parameter + ".name", "Function tool choice requires a name");
        }
        Json::Value mapped(Json::objectValue);
        mapped["type"] = "function";
        Json::Value fn(Json::objectValue);
        fn["name"] = std::move(name);
        mapped["function"] = std::move(fn);
        out["tool_choice"] = std::move(mapped);
    } else if (type == "allowed_tools") {
        Json::Value mapped(Json::objectValue);
        mapped["type"] = "allowed_tools";
        Json::Value allowed(Json::objectValue);
        if (obj.isMember("mode") && !obj["mode"].isNull()) {
            allowed["mode"] = String(obj["mode"], parameter + ".mode", false, 16);
        } else {
            allowed["mode"] = "auto";
        }
        if (!obj.isMember("tools") || !obj["tools"].isArray()) {
            Invalid(parameter + ".tools", "Expected an array of allowed tools");
        }
        Json::Value tools(Json::arrayValue);
        for (Json::ArrayIndex i = 0; i < obj["tools"].size(); ++i) {
            const auto& entry = obj["tools"][i];
            const auto prefix = parameter + ".tools[" + std::to_string(i) + "]";
            const auto& e = RequireObject(entry, prefix);
            std::string name;
            if (e.isMember("name") && e["name"].isString()) {
                name = Identifier(e["name"], prefix + ".name");
            } else if (e.isMember("function") && e["function"].isObject()) {
                name = Identifier(e["function"]["name"], prefix + ".function.name");
            } else {
                Invalid(prefix + ".name", "Allowed tool requires a name");
            }
            Json::Value mappedTool(Json::objectValue);
            mappedTool["type"] = "function";
            Json::Value fn(Json::objectValue);
            fn["name"] = std::move(name);
            mappedTool["function"] = std::move(fn);
            tools.append(std::move(mappedTool));
        }
        allowed["tools"] = std::move(tools);
        mapped["allowed_tools"] = std::move(allowed);
        out["tool_choice"] = std::move(mapped);
    } else {
        Invalid(parameter + ".type", "Only function and allowed_tools choices are supported");
    }
    return {};
}

Json::Value BuildChatToolFromResponses(const Json::Value& tool, const std::string& parameter) {
    const auto& obj = RequireObject(tool, parameter);
    const auto type = obj.isMember("type") && obj["type"].isString()
        ? obj["type"].asString() : std::string("function");
    if (type != "function") {
        throw ApiError(400, "unsupported_parameter",
                       "Only function tools are supported on /v1/responses", parameter + ".type");
    }
    const Json::Value* fnSrc = &obj;
    if (obj.isMember("function") && obj["function"].isObject()) fnSrc = &obj["function"];
    Json::Value out(Json::objectValue);
    out["type"] = "function";
    Json::Value fn(Json::objectValue);
    fn["name"] = RequiredString(*fnSrc, "name", parameter, kMaxIdentifierBytes);
    if (fnSrc->isMember("description") && !(*fnSrc)["description"].isNull()) {
        fn["description"] = String((*fnSrc)["description"], parameter + ".description", true,
                                   kMaxToolDescriptionBytes);
    }
    if (fnSrc->isMember("parameters") && !(*fnSrc)["parameters"].isNull()) {
        const auto& parameters = (*fnSrc)["parameters"];
        if (!parameters.isObject()) Invalid(parameter + ".parameters", "Expected a JSON object");
        fn["parameters"] = parameters;
    } else {
        fn["parameters"] = Json::Value(Json::objectValue);
    }
    if (fnSrc->isMember("strict") && !(*fnSrc)["strict"].isNull()) {
        if (!(*fnSrc)["strict"].isBool()) Invalid(parameter + ".strict", "Expected a boolean");
        fn["strict"] = (*fnSrc)["strict"];
    }
    out["function"] = std::move(fn);
    return out;
}

} // namespace

std::string TranslateMessagesToChatRequest(std::string_view body, const ChatSettings& settings) {
    const size_t parseLimit = settings.allowVision ? kMaxVisionBodyBytes : settings.maxBodyBytes;
    const auto root = ParseBody(body, parseLimit);
    Json::Value out(Json::objectValue);
    CopyField(root, out, "model");

    if (!root.isMember("max_tokens") || root["max_tokens"].isNull()) {
        Invalid("max_tokens", "max_tokens is required");
    }
    if (!IsPositiveInteger(root["max_tokens"])) {
        Invalid("max_tokens", "max_tokens must be a positive integer");
    }
    out["max_tokens"] = root["max_tokens"];

    CopyField(root, out, "stream");
    CopyField(root, out, "stream_options");
    CopyField(root, out, "temperature");
    CopyField(root, out, "top_p");
    CopyField(root, out, "top_k");
    CopyField(root, out, "seed");
    CopyField(root, out, "repetition_penalty");
    CopyField(root, out, "presence_penalty");
    CopyField(root, out, "frequency_penalty");
    CopyField(root, out, "parallel_tool_calls");
    CopyField(root, out, "cache_prompt");
    CopyField(root, out, "user");
    CopyField(root, out, "metadata");
    CopyField(root, out, "prompt_cache_key");
    CopyField(root, out, "service_tier");

    if (root.isMember("stop_sequences") && !root["stop_sequences"].isNull()) {
        const auto& stops = root["stop_sequences"];
        if (!stops.isArray()) Invalid("stop_sequences", "Expected an array of strings");
        if (!stops.empty()) {
            Json::Value mapped(Json::arrayValue);
            for (Json::ArrayIndex i = 0; i < stops.size(); ++i) {
                mapped.append(String(stops[i], "stop_sequences[" + std::to_string(i) + "]",
                                     false, kMaxStopSequenceBytes));
            }
            out["stop"] = std::move(mapped);
        }
    }

    if (root.isMember("thinking") && !root["thinking"].isNull()) {
        const auto& thinking = RequireObject(root["thinking"], "thinking");
        const auto type = RequiredString(thinking, "type", "thinking", 32);
        if (type == "enabled") {
            if (!thinking.isMember("budget_tokens") || !IsPositiveInteger(thinking["budget_tokens"])) {
                Invalid("thinking.budget_tokens", "thinking.budget_tokens must be a positive integer");
            }
            out["enable_thinking"] = true;
            out["thinking_budget"] = thinking["budget_tokens"];
        } else if (type == "disabled") {
            out["enable_thinking"] = false;
        } else if (type == "adaptive") {
            out["enable_thinking"] = true;
        } else {
            Invalid("thinking.type", "Only enabled, disabled, and adaptive thinking are supported");
        }
    }

    Json::Value messages(Json::arrayValue);
    if (root.isMember("system") && !root["system"].isNull()) {
        std::string systemText;
        const auto& system = root["system"];
        if (system.isString()) {
            systemText = system.asString();
        } else if (system.isArray()) {
            for (Json::ArrayIndex i = 0; i < system.size(); ++i) {
                const auto& block = system[i];
                const auto prefix = "system[" + std::to_string(i) + "]";
                const auto& obj = RequireObject(block, prefix);
                const auto type = RequiredString(obj, "type", prefix, 32);
                if (type != "text") Invalid(prefix + ".type", "Only text system blocks are supported");
                const auto text = String(obj["text"], prefix + ".text", true, kMaxToolArgumentBytes);
                if (!systemText.empty() && !text.empty()) systemText.push_back('\n');
                systemText += text;
            }
        } else {
            Invalid("system", "system must be a string or an array of text blocks");
        }
        Json::Value sys(Json::objectValue);
        sys["role"] = "system";
        sys["content"] = std::move(systemText);
        messages.append(std::move(sys));
    }

    if (!root.isMember("messages") || !root["messages"].isArray() || root["messages"].empty()) {
        Invalid("messages", "Expected between 1 and 16384 messages");
    }
    if (root["messages"].size() > kMaxMessages) {
        Invalid("messages", "Expected between 1 and 16384 messages");
    }
    for (Json::ArrayIndex index = 0; index < root["messages"].size(); ++index) {
        const auto& msg = root["messages"][index];
        const auto prefix = "messages[" + std::to_string(index) + "]";
        const auto& obj = RequireObject(msg, prefix);
        const auto role = RequiredString(obj, "role", prefix, 16);
        if (role != "user" && role != "assistant") {
            Invalid(prefix + ".role", "Only user and assistant messages are supported");
        }
        if (!obj.isMember("content") || obj["content"].isNull()) {
            Invalid(prefix + ".content", "Message content is required");
        }
        const auto& content = obj["content"];
        if (role == "assistant") {
            std::string text;
            std::string reasoning;
            Json::Value toolCalls(Json::arrayValue);
            if (content.isString()) {
                text = content.asString();
            } else if (content.isArray()) {
                for (Json::ArrayIndex b = 0; b < content.size(); ++b) {
                    const auto& block = content[b];
                    const auto bp = prefix + ".content[" + std::to_string(b) + "]";
                    const auto& bobj = RequireObject(block, bp);
                    const auto type = RequiredString(bobj, "type", bp, 32);
                    if (type == "text") {
                        text += String(bobj["text"], bp + ".text", true, kMaxToolArgumentBytes);
                    } else if (type == "thinking") {
                        reasoning += AnthropicReasoningOrText(bobj, "thinking", bp);
                    } else if (type == "redacted_thinking") {
                        continue;
                    } else if (type == "tool_use") {
                        const auto id = RequiredString(bobj, "id", bp, kMaxToolCallIdBytes);
                        const auto name = Identifier(bobj["name"], bp + ".name");
                        Json::Value input(Json::objectValue);
                        if (bobj.isMember("input") && !bobj["input"].isNull()) {
                            if (!bobj["input"].isObject()) Invalid(bp + ".input", "Expected a JSON object");
                            input = bobj["input"];
                        }
                        Json::Value call(Json::objectValue);
                        call["id"] = id;
                        call["type"] = "function";
                        call["function"]["name"] = name;
                        call["function"]["arguments"] = JsonText(input);
                        toolCalls.append(std::move(call));
                    } else {
                        Invalid(bp + ".type", "Unsupported assistant content block type");
                    }
                }
            } else {
                Invalid(prefix + ".content", "Message content must be text or an array of content blocks");
            }
            Json::Value outMsg(Json::objectValue);
            outMsg["role"] = "assistant";
            outMsg["content"] = (!toolCalls.empty() && text.empty())
                ? Json::Value(Json::nullValue) : Json::Value(text);
            if (!reasoning.empty()) outMsg["reasoning_content"] = std::move(reasoning);
            if (!toolCalls.empty()) outMsg["tool_calls"] = std::move(toolCalls);
            messages.append(std::move(outMsg));
        } else {
            struct PendingToolResult {
                std::string id;
                std::string content;
            };
            std::vector<PendingToolResult> toolResults;
            Json::Value parts(Json::arrayValue);
            std::string plainText;
            bool hasImages = false;
            if (content.isString()) {
                plainText = content.asString();
            } else if (content.isArray()) {
                for (Json::ArrayIndex b = 0; b < content.size(); ++b) {
                    const auto& block = content[b];
                    const auto bp = prefix + ".content[" + std::to_string(b) + "]";
                    const auto& bobj = RequireObject(block, bp);
                    const auto type = RequiredString(bobj, "type", bp, 32);
                    if (type == "text") {
                        const auto textPart = String(bobj["text"], bp + ".text", true, kMaxToolArgumentBytes);
                        plainText += textPart;
                        AppendTextPart(parts, textPart);
                    } else if (type == "image") {
                        hasImages = true;
                        AppendImagePart(parts, AnthropicImageToDataUri(bobj, bp));
                    } else if (type == "tool_result") {
                        PendingToolResult result;
                        result.id = RequiredString(bobj, "tool_use_id", bp, kMaxToolCallIdBytes);
                        result.content = AnthropicToolResultContent(bobj["content"], bp + ".content");
                        toolResults.push_back(std::move(result));
                    } else {
                        Invalid(bp + ".type", "Unsupported user content block type");
                    }
                }
            } else {
                Invalid(prefix + ".content", "Message content must be text or an array of content blocks");
            }
            for (auto& result : toolResults) {
                Json::Value toolMsg(Json::objectValue);
                toolMsg["role"] = "tool";
                toolMsg["tool_call_id"] = std::move(result.id);
                toolMsg["content"] = std::move(result.content);
                messages.append(std::move(toolMsg));
            }
            if (!parts.empty() || toolResults.empty()) {
                Json::Value userMsg(Json::objectValue);
                userMsg["role"] = "user";
                if (hasImages) {
                    userMsg["content"] = std::move(parts);
                } else {
                    userMsg["content"] = std::move(plainText);
                }
                messages.append(std::move(userMsg));
            }
        }
    }
    out["messages"] = std::move(messages);

    if (root.isMember("tools") && !root["tools"].isNull()) {
        const auto& tools = root["tools"];
        if (!tools.isArray() || tools.size() > kMaxTools) {
            Invalid("tools", "Expected at most 512 function tools");
        }
        Json::Value mapped(Json::arrayValue);
        for (Json::ArrayIndex i = 0; i < tools.size(); ++i) {
            mapped.append(BuildChatToolFromAnthropic(tools[i], "tools[" + std::to_string(i) + "]"));
        }
        out["tools"] = std::move(mapped);
    }
    if (root.isMember("tool_choice") && !root["tool_choice"].isNull()) {
        TranslateAnthropicToolChoice(root["tool_choice"], out, "tool_choice");
    }
    return JsonText(out);
}

std::string TranslateResponsesToChatRequest(std::string_view body, const ChatSettings& settings) {
    const size_t parseLimit = settings.allowVision ? kMaxVisionBodyBytes : settings.maxBodyBytes;
    const auto root = ParseBody(body, parseLimit);
    Json::Value out(Json::objectValue);
    CopyField(root, out, "model");

    CopyField(root, out, "stream");
    CopyField(root, out, "stream_options");
    CopyField(root, out, "temperature");
    CopyField(root, out, "top_p");
    CopyField(root, out, "top_k");
    CopyField(root, out, "seed");
    CopyField(root, out, "repetition_penalty");
    CopyField(root, out, "presence_penalty");
    CopyField(root, out, "frequency_penalty");
    CopyField(root, out, "parallel_tool_calls");
    CopyField(root, out, "cache_prompt");
    CopyField(root, out, "user");
    CopyField(root, out, "metadata");
    CopyField(root, out, "prompt_cache_key");
    CopyField(root, out, "service_tier");
    CopyField(root, out, "stop");
    CopyField(root, out, "reasoning");
    CopyField(root, out, "reasoning_effort");
    CopyField(root, out, "enable_thinking");
    CopyField(root, out, "max_thinking_tokens");
    CopyField(root, out, "thinking_budget");
    CopyField(root, out, "thinking_budget_tokens");
    if (root.isMember("max_output_tokens") && !root["max_output_tokens"].isNull()) {
        if (!IsPositiveInteger(root["max_output_tokens"])) {
            Invalid("max_output_tokens", "max_output_tokens must be a positive integer");
        }
        out["max_tokens"] = root["max_output_tokens"];
    }
    if (root.isMember("previous_response_id") && !root["previous_response_id"].isNull()) {
        throw ApiError(400, "unsupported_parameter",
                       "previous_response_id is not supported; send the full conversation in input",
                       "previous_response_id");
    }
    if (root.isMember("conversation") && !root["conversation"].isNull()) {
        throw ApiError(400, "unsupported_parameter",
                       "conversation is not supported; send the full conversation in input",
                       "conversation");
    }
    if (root.isMember("background") && root["background"].isBool() && root["background"].asBool()) {
        throw ApiError(400, "unsupported_parameter",
                       "background responses are not supported", "background");
    }

    Json::Value messages(Json::arrayValue);
    if (root.isMember("instructions") && !root["instructions"].isNull()) {
        Json::Value sys(Json::objectValue);
        sys["role"] = "system";
        sys["content"] = String(root["instructions"], "instructions", true, kMaxToolArgumentBytes);
        messages.append(std::move(sys));
    }

    auto appendAssistantToolCall = [&](std::string callId, std::string name, std::string arguments) {
        if (messages.empty() || !messages[messages.size() - 1].isObject() ||
            messages[messages.size() - 1]["role"].asString() != "assistant" ||
            messages[messages.size() - 1]["content"].isArray()) {
            Json::Value assistant(Json::objectValue);
            assistant["role"] = "assistant";
            assistant["content"] = Json::Value(Json::nullValue);
            messages.append(std::move(assistant));
        }
        Json::Value& assistant = messages[messages.size() - 1];
        if (!assistant.isMember("tool_calls") || !assistant["tool_calls"].isArray()) {
            assistant["tool_calls"] = Json::Value(Json::arrayValue);
        }
        Json::Value call(Json::objectValue);
        call["id"] = std::move(callId);
        call["type"] = "function";
        call["function"]["name"] = std::move(name);
        call["function"]["arguments"] = std::move(arguments);
        assistant["tool_calls"].append(std::move(call));
    };

    auto appendResponsesItem = [&](const Json::Value& item, const std::string& prefix) {
        const auto& obj = RequireObject(item, prefix);
        const auto type = obj.isMember("type") && obj["type"].isString()
            ? obj["type"].asString() : std::string{};
        if (type == "message" || (type.empty() && obj.isMember("role"))) {
            const auto role = RequiredString(obj, "role", prefix, 16);
            if (role != "user" && role != "assistant" && role != "system" && role != "developer") {
                Invalid(prefix + ".role", "Unsupported Responses message role");
            }
            std::string text;
            Json::Value parts(Json::arrayValue);
            bool hasImages = false;
            if (obj.isMember("content") && !obj["content"].isNull()) {
                const auto& content = obj["content"];
                if (content.isString()) {
                    text = content.asString();
                } else if (content.isArray()) {
                    for (Json::ArrayIndex p = 0; p < content.size(); ++p) {
                        const auto& part = content[p];
                        const auto pp = prefix + ".content[" + std::to_string(p) + "]";
                        const auto& pobj = RequireObject(part, pp);
                        const auto ptype = RequiredString(pobj, "type", pp, 32);
                        if (ptype == "input_text" || ptype == "output_text" || ptype == "text") {
                            const auto t = String(pobj["text"], pp + ".text", true, kMaxToolArgumentBytes);
                            text += t;
                            AppendTextPart(parts, t);
                        } else if (ptype == "input_image") {
                            hasImages = true;
                            std::string uri;
                            if (pobj.isMember("image_url") && pobj["image_url"].isString()) {
                                uri = pobj["image_url"].asString();
                            } else if (pobj.isMember("image_url") && pobj["image_url"].isObject()) {
                                uri = String(pobj["image_url"]["url"], pp + ".image_url.url", false,
                                             kMaxVisionBodyBytes);
                            } else if (pobj.isMember("url") && pobj["url"].isString()) {
                                uri = pobj["url"].asString();
                            } else {
                                Invalid(pp + ".image_url", "input_image requires image_url");
                            }
                            AppendImagePart(parts, uri);
                        } else {
                            Invalid(pp + ".type", "Unsupported Responses content part type");
                        }
                    }
                } else {
                    Invalid(prefix + ".content", "Message content must be text or an array of content parts");
                }
            }
            Json::Value outMsg(Json::objectValue);
            outMsg["role"] = role;
            if (role == "user") {
                if (hasImages) outMsg["content"] = std::move(parts);
                else outMsg["content"] = std::move(text);
            } else {
                outMsg["content"] = std::move(text);
            }
            messages.append(std::move(outMsg));
        } else if (type == "function_call") {
            const auto callId = obj.isMember("call_id")
                ? String(obj["call_id"], prefix + ".call_id", false, kMaxToolCallIdBytes)
                : RequiredString(obj, "id", prefix, kMaxToolCallIdBytes);
            const auto name = Identifier(obj["name"], prefix + ".name");
            std::string arguments;
            if (obj["arguments"].isString()) {
                arguments = obj["arguments"].asString();
            } else if (obj.isMember("arguments") && !obj["arguments"].isNull()) {
                arguments = JsonText(obj["arguments"]);
            } else {
                arguments = "{}";
            }
            appendAssistantToolCall(callId, name, std::move(arguments));
        } else if (type == "function_call_output") {
            const auto callId = RequiredString(obj, "call_id", prefix, kMaxToolCallIdBytes);
            std::string output;
            if (obj["output"].isString()) {
                output = obj["output"].asString();
            } else if (obj.isMember("output") && !obj["output"].isNull()) {
                if (obj["output"].isArray()) {
                    std::string joined;
                    for (Json::ArrayIndex p = 0; p < obj["output"].size(); ++p) {
                        const auto& part = obj["output"][p];
                        if (part.isObject() && part.isMember("text") && part["text"].isString()) {
                            if (!joined.empty()) joined.push_back('\n');
                            joined += part["text"].asString();
                        }
                    }
                    output = std::move(joined);
                } else {
                    output = JsonText(obj["output"]);
                }
            }
            Json::Value toolMsg(Json::objectValue);
            toolMsg["role"] = "tool";
            toolMsg["tool_call_id"] = callId;
            toolMsg["content"] = std::move(output);
            messages.append(std::move(toolMsg));
        } else if (type == "reasoning") {
            return;
        } else if (type == "item_reference") {
            throw ApiError(400, "unsupported_parameter",
                           "item_reference is not supported; send full input items",
                           prefix + ".type");
        } else {
            Invalid(prefix + ".type", "Unsupported Responses input item type");
        }
    };

    if (!root.isMember("input") || root["input"].isNull()) {
        Invalid("input", "input is required");
    }
    const auto& input = root["input"];
    if (input.isString()) {
        Json::Value userMsg(Json::objectValue);
        userMsg["role"] = "user";
        userMsg["content"] = input.asString();
        messages.append(std::move(userMsg));
    } else if (input.isArray()) {
        if (input.empty()) Invalid("input", "input array must not be empty");
        for (Json::ArrayIndex i = 0; i < input.size(); ++i) {
            const auto prefix = "input[" + std::to_string(i) + "]";
            if (input[i].isString()) {
                Json::Value userMsg(Json::objectValue);
                userMsg["role"] = "user";
                userMsg["content"] = input[i].asString();
                messages.append(std::move(userMsg));
            } else {
                appendResponsesItem(input[i], prefix);
            }
        }
    } else if (input.isObject()) {
        appendResponsesItem(input, "input");
    } else {
        Invalid("input", "input must be a string or an array of input items");
    }
    if (messages.empty()) {
        Invalid("input", "input did not contain any conversation messages");
    }
    out["messages"] = std::move(messages);

    if (root.isMember("tools") && !root["tools"].isNull()) {
        const auto& tools = root["tools"];
        if (!tools.isArray() || tools.size() > kMaxTools) {
            Invalid("tools", "Expected at most 512 function tools");
        }
        Json::Value mapped(Json::arrayValue);
        for (Json::ArrayIndex i = 0; i < tools.size(); ++i) {
            mapped.append(BuildChatToolFromResponses(tools[i], "tools[" + std::to_string(i) + "]"));
        }
        out["tools"] = std::move(mapped);
    }
    if (root.isMember("tool_choice") && !root["tool_choice"].isNull()) {
        TranslateResponsesToolChoice(root["tool_choice"], out, "tool_choice");
    }
    return JsonText(out);
}

PreparedChat PrepareResponses(std::string_view body, const Tokenizer& tokenizer,
                              const ChatSettings& settings) {
    auto translated = TranslateResponsesToChatRequest(body, settings);
    auto prepared = PrepareChat(translated, tokenizer, settings);
    prepared.protocol = ApiProtocol::Responses;
    return prepared;
}

PreparedChat PrepareMessages(std::string_view body, const Tokenizer& tokenizer,
                             const ChatSettings& settings) {
    auto translated = TranslateMessagesToChatRequest(body, settings);
    auto prepared = PrepareChat(translated, tokenizer, settings);
    prepared.protocol = ApiProtocol::Messages;
    return prepared;
}

} // namespace aila::server
