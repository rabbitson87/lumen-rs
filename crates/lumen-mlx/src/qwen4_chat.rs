//! Qwen4 MoE's text template. Keep client bytes separate from control tokens
//! even when a message, schema or tool result spells a special token.
use crate::chat_io::{
    ChatTurn, PromptSource, ReasoningEffort, ToolDef, split_reasoning_envelope,
    tool_results_in_call_order,
};
use crate::prompt_text::PromptText;
use crate::qwen3_5_tools::{push_tool_xml, tool_def_to_json};
use anyhow::{Result, bail};
use serde::Serialize;
use serde_json::Value;
use std::io::{self, Write};

// Match the upstream encoder's json.dumps(..., ensure_ascii=False). Insert
// spaces only at structural separators, never in a schema's string contents.
struct SpacedJson;

impl serde_json::ser::Formatter for SpacedJson {
    fn begin_array_value<W: Write + ?Sized>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }

    fn begin_object_key<W: Write + ?Sized>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        self.begin_array_value(w, first)
    }

    fn begin_object_value<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }
}

fn spaced_json(value: &Value) -> String {
    let mut bytes = Vec::new();
    value
        .serialize(&mut serde_json::Serializer::with_formatter(
            &mut bytes, SpacedJson,
        ))
        .expect("a JSON value can always be serialized into a Vec");
    String::from_utf8(bytes).expect("serde_json emits UTF-8")
}

pub(crate) fn header(thinking: bool) -> &'static str {
    if thinking {
        "<|im_start|>assistant\n<think>"
    } else {
        "<|im_start|>assistant\n<think></think>"
    }
}

pub(crate) fn head(
    thinking: bool,
    tools: &[ToolDef<'_>],
    effort: Option<ReasoningEffort>,
) -> PromptText {
    let level = match (thinking, effort) {
        (false, _) => "off",
        (_, Some(ReasoningEffort::Low)) => "low",
        (_, Some(ReasoningEffort::Xhigh)) => "xhigh",
        _ => "high",
    };
    let mut s = PromptText::new();
    s.push_str("<|im_start|>system\nReasoning effort is set to ");
    s.push_str(level);
    s.push('.');
    if !tools.is_empty() {
        s.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for tool in tools {
            s.push_content(&spaced_json(&tool_def_to_json(tool)));
            s.push('\n');
        }
        s.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    s.push_str("<|im_end|>\n");
    s
}

fn push_turn(s: &mut PromptText, turn: &ChatTurn<'_>) {
    match turn {
        ChatTurn::System(text) => {
            s.push_str("<|im_start|>system\n");
            s.push_content(text);
        }
        ChatTurn::User(text) => {
            s.push_str("<|im_start|>user\n");
            s.push_content(text);
        }
        ChatTurn::Assistant { text, tool_calls } => {
            let (reasoning, visible) = split_reasoning_envelope(text);
            s.push_str(header(true));
            s.push_content(reasoning.trim());
            s.push_str("</think>");
            s.push_content(visible.trim());
            for call in *tool_calls {
                push_tool_xml(s, call, |v| match v {
                    Value::String(text) => text.clone(),
                    other => spaced_json(other),
                });
            }
        }
        ChatTurn::Tool { content, .. } => {
            s.push_str("<|im_start|>tool\n");
            s.push_content(content);
            s.push('\n');
        }
    }
    s.push_str("<|im_end|>\n");
}

pub(crate) fn render(
    source: PromptSource<'_, '_>,
    thinking: bool,
    tools: &[ToolDef<'_>],
    effort: Option<ReasoningEffort>,
) -> Result<PromptText> {
    let mut s = head(thinking, tools, effort);
    match source {
        PromptSource::History(turns) => {
            for turn in tool_results_in_call_order(turns).iter() {
                push_turn(&mut s, turn);
            }
        }
        PromptSource::Flat(messages) => {
            for (role, text) in messages {
                let turn = match role.as_str() {
                    "system" | "developer" => ChatTurn::System(text),
                    "user" => ChatTurn::User(text),
                    "assistant" => ChatTurn::Assistant {
                        text,
                        tool_calls: &[],
                    },
                    "tool" => ChatTurn::Tool {
                        content: text,
                        name: None,
                        tool_call_id: "",
                    },
                    _ => bail!("unsupported Qwen4 chat role {role:?}"),
                };
                push_turn(&mut s, &turn);
            }
        }
    }
    s.push_str(header(thinking));
    Ok(s)
}
