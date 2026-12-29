#pragma once

#include "server-context.h"

#include <algorithm>
#include <cctype>
#include <optional>
#include <stdexcept>
#include <string_view>

static std::optional<std::string_view> sagemaker_route(const server_http_req & req) {
    constexpr std::string_view header = "x-amzn-sagemaker-custom-attributes";
    constexpr std::string_view key = "route=";
    constexpr std::string_view separators = ",; \t\r\n";
    std::optional<std::string_view> route;
    for (const auto & [name, value] : req.headers) {
        if (!std::equal(name.begin(), name.end(), header.begin(), header.end(),
                        [](unsigned char a, char b) { return std::tolower(a) == b; })) {
            continue;
        }
        const std::string_view attrs = value;
        for (auto pos = attrs.find_first_not_of(separators); pos != attrs.npos;) {
            const auto end = attrs.find_first_of(separators, pos);
            const auto attr = attrs.substr(pos, end - pos);
            if (attr.substr(0, key.size()) == key) {
                if (route || attr.size() == key.size()) {
                    throw std::invalid_argument("invalid SageMaker route");
                }
                route = attr.substr(key.size());
            }
            pos = attrs.find_first_not_of(separators, end);
        }
    }
    return route;
}

static const server_http_context::handler_t & sagemaker_handler(const server_routes & routes, std::string_view route) {
    static constexpr struct {
        std::string_view path;
        server_http_context::handler_t server_routes::* handler;
    } allowed[] = {
        {"/props",                      &server_routes::post_props},
        {"/completion",                 &server_routes::post_completions},
        {"/completions",                &server_routes::post_completions},
        {"/v1/completions",             &server_routes::post_completions_oai},
        {"/chat/completions",           &server_routes::post_chat_completions},
        {"/v1/chat/completions",        &server_routes::post_chat_completions},
        {"/v1/responses",               &server_routes::post_responses_oai},
        {"/responses",                  &server_routes::post_responses_oai},
        {"/v1/audio/transcriptions",    &server_routes::post_transcriptions_oai},
        {"/audio/transcriptions",       &server_routes::post_transcriptions_oai},
        {"/v1/messages",                &server_routes::post_anthropic_messages},
        {"/v1/messages/count_tokens",   &server_routes::post_anthropic_count_tokens},
        {"/infill",                     &server_routes::post_infill},
        {"/embedding",                  &server_routes::post_embeddings},
        {"/embeddings",                 &server_routes::post_embeddings},
        {"/v1/embeddings",              &server_routes::post_embeddings_oai},
        {"/rerank",                     &server_routes::post_rerank},
        {"/reranking",                  &server_routes::post_rerank},
        {"/v1/rerank",                  &server_routes::post_rerank},
        {"/v1/reranking",               &server_routes::post_rerank},
        {"/tokenize",                   &server_routes::post_tokenize},
        {"/detokenize",                 &server_routes::post_detokenize},
        {"/apply-template",             &server_routes::post_apply_template},
        {"/lora-adapters",              &server_routes::post_lora_adapters},
    };
    for (const auto & entry : allowed) {
        if (entry.path == route) {
            return routes.*entry.handler;
        }
    }
    throw std::invalid_argument("unsupported SageMaker route: " + std::string(route));
}
