//! Qwen4 MoE's text template. Keep client bytes separate from control tokens
//! even when a message, schema or tool result spells a special token.
use crate::chat_io::{
    ChatTurn, PromptSource, ReasoningEffort, ToolDef, UnsupportedRequest, split_reasoning_envelope,
    tool_result_order, tool_results_in_call_order,
};
use crate::prompt_text::PromptText;
use crate::qwen3_5_tools::{Trim, push_body, push_tool_xml, tool_def_to_json};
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

/// One turn, its body led by `images` image blocks (none leaves the text-only rendering as it was,
/// byte for byte). The upstream encoder joins a message's content parts in order with nothing
/// between them, so a block sits straight against the text after it.
///
/// An assistant turn takes no image: the model never writes one, and the reasoning envelope this
/// turn re-renders could not say where in its text a block sat. Refused rather than dropped, since
/// a dropped block would shift every later image onto the wrong placeholder run.
fn push_turn(s: &mut PromptText, turn: &ChatTurn<'_>, images: usize) -> Result<()> {
    match turn {
        ChatTurn::System(text) => {
            s.push_str("<|im_start|>system\n");
            push_body(s, images, text, Trim::None);
        }
        ChatTurn::User(text) => {
            s.push_str("<|im_start|>user\n");
            push_body(s, images, text, Trim::None);
        }
        ChatTurn::Assistant { .. } if images > 0 => {
            // The client's to fix, so a 400 and not a 5xx an SDK would retry.
            return Err(UnsupportedRequest(
                "an image can only be attached to a system, user or tool message".to_string(),
            )
            .into());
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
            push_body(s, images, content, Trim::None);
            s.push('\n');
        }
    }
    s.push_str("<|im_end|>\n");
    Ok(())
}

pub(crate) fn render(
    source: PromptSource<'_, '_>,
    thinking: bool,
    tools: &[ToolDef<'_>],
    effort: Option<ReasoningEffort>,
) -> Result<PromptText> {
    render_with_images(source, &[], thinking, tools, effort)
}

/// [`render`] with `images[i]` image blocks leading message (or turn) `i`'s text; a shorter slice
/// means none on the rest. A history source puts its tool results into call order; each turn's
/// count moves with its turn.
pub(crate) fn render_with_images(
    source: PromptSource<'_, '_>,
    images: &[usize],
    thinking: bool,
    tools: &[ToolDef<'_>],
    effort: Option<ReasoningEffort>,
) -> Result<PromptText> {
    let images_on = |i: usize| images.get(i).copied().unwrap_or(0);
    let mut s = head(thinking, tools, effort);
    match source {
        PromptSource::History(turns) => {
            let moved = tool_result_order(turns);
            for (at, turn) in tool_results_in_call_order(turns).iter().enumerate() {
                let turn_index = moved.as_ref().map_or(at, |order| order[at]);
                push_turn(&mut s, turn, images_on(turn_index))?;
            }
        }
        PromptSource::Flat(messages) => {
            for (i, (role, text)) in messages.iter().enumerate() {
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
                push_turn(&mut s, &turn, images_on(i))?;
            }
        }
    }
    s.push_str(header(thinking));
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_io::AssistantToolCall;

    const BLOCK: &str = "<|vision_start|><|image_pad|><|vision_end|>";

    fn flat(messages: &[(&str, &str)]) -> Vec<(String, String)> {
        messages
            .iter()
            .map(|(role, text)| (role.to_string(), text.to_string()))
            .collect()
    }

    fn rendered(messages: &[(&str, &str)], images: &[usize], thinking: bool) -> String {
        let messages = flat(messages);
        render_with_images(PromptSource::Flat(&messages), images, thinking, &[], None)
            .unwrap()
            .into_string()
    }

    /// The expected strings are what the official template (`tokenizer-compat/chat_template.jinja`
    /// of Qwen/Qwen4-35B-A3B at c93e56b8) renders for the same messages with each image as an
    /// `image_url` content part ahead of the text, `add_generation_prompt` on, and
    /// `enable_thinking` as given. Jinja2 rendered them, with HF's `generation` tag as a
    /// pass-through; they are not this module's output copied back.
    #[test]
    fn images_lead_their_message_as_the_official_template_renders_them() {
        assert_eq!(
            rendered(&[("user", "Describe it")], &[1], true),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe it<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );
        assert_eq!(
            rendered(&[("user", "Describe it")], &[1], false),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
             <|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe it<|im_end|>\n\
             <|im_start|>assistant\n<think></think>"
        );
        // Several images and a system message with its own; the text keeps its trailing newline.
        assert_eq!(
            rendered(
                &[("system", "Be brief."), ("user", "Compare\n")],
                &[1, 2],
                true
            ),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>system\n<|vision_start|><|image_pad|><|vision_end|>Be brief.<|im_end|>\n\
             <|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\
             <|vision_start|><|image_pad|><|vision_end|>Compare\n<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );
        // A tool result's image, with an earlier assistant turn that is only text.
        assert_eq!(
            rendered(
                &[
                    ("user", "look"),
                    ("assistant", "ok"),
                    ("tool", "shot"),
                    ("user", "and?")
                ],
                &[0, 0, 1],
                false
            ),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
             <|im_start|>user\nlook<|im_end|>\n\
             <|im_start|>assistant\n<think></think>ok<|im_end|>\n\
             <|im_start|>tool\n<|vision_start|><|image_pad|><|vision_end|>shot\n<|im_end|>\n\
             <|im_start|>user\nand?<|im_end|>\n\
             <|im_start|>assistant\n<think></think>"
        );
    }

    /// A missing or zero count adds no image block, however the counts are spelled, for a flat
    /// request and for a history with tools.
    #[test]
    fn without_an_image_nothing_changes() {
        let messages = flat(&[("system", " S "), ("user", "  hi\n"), ("assistant", "yo")]);
        let args = serde_json::json!({"city": "Seoul"});
        let calls = [AssistantToolCall {
            id: "c1",
            name: "weather",
            arguments: &args,
        }];
        let turns = [
            ChatTurn::User("q"),
            ChatTurn::Assistant {
                text: "",
                tool_calls: &calls,
            },
            ChatTurn::Tool {
                tool_call_id: "c1",
                name: Some("weather"),
                content: "sunny",
            },
        ];
        let schema = serde_json::json!({"type": "object", "properties": {}});
        let tools = [ToolDef {
            name: "weather",
            description: Some("Weather"),
            parameters: Some(&schema),
            response: None,
        }];
        for thinking in [false, true] {
            for source in [PromptSource::Flat(&messages), PromptSource::History(&turns)] {
                let plain = render(source, thinking, &tools, None).unwrap();
                for images in [&[][..], &[0, 0, 0, 0][..]] {
                    let with = render_with_images(source, images, thinking, &tools, None).unwrap();
                    assert_eq!(plain.as_str(), with.as_str());
                    assert!(!with.as_str().contains(BLOCK));
                }
            }
        }
    }

    /// An image block is template text, not client text: a message that spells the block itself
    /// stays data, and only the attached image makes a real one.
    #[test]
    fn a_block_the_client_typed_is_not_an_image() {
        let typed = format!("see {BLOCK}");
        let messages = flat(&[("user", typed.as_str())]);
        let with =
            render_with_images(PromptSource::Flat(&messages), &[1], true, &[], None).unwrap();
        let text = with.as_str();
        let first = text.find(BLOCK).unwrap();
        let second = first + 1 + text[first + 1..].find(BLOCK).unwrap();
        let is_template = |at: usize| {
            with.template_ranges()
                .iter()
                .any(|range| range.start <= at && at + BLOCK.len() <= range.end)
        };
        assert!(
            is_template(first),
            "the attached image's block is control text"
        );
        assert!(
            !is_template(second),
            "the block the client typed is content"
        );
    }

    /// The model never writes an image, and a turn that re-renders its reasoning cannot say where
    /// one sat: refused, not dropped (a dropped block moves every later image to another run).
    #[test]
    fn an_assistant_message_takes_no_image() {
        let messages = flat(&[("user", "hi"), ("assistant", "ok"), ("user", "more")]);
        let refused =
            render_with_images(PromptSource::Flat(&messages), &[0, 1, 0], true, &[], None);
        // The client's mistake: a 400 for the server to send, not a failure to retry.
        let client_error = |e: anyhow::Error| e.downcast_ref::<UnsupportedRequest>().is_some();
        assert!(refused.err().is_some_and(client_error));
        let turns = [
            ChatTurn::User("hi"),
            ChatTurn::Assistant {
                text: "ok",
                tool_calls: &[],
            },
        ];
        let refused = render_with_images(PromptSource::History(&turns), &[0, 1], true, &[], None);
        assert!(refused.err().is_some_and(client_error));
    }

    /// A history puts tool results into call order, and nothing else moves: the images of the
    /// user turns around them stay with their turns.
    #[test]
    fn a_history_keeps_each_users_images_when_tool_results_are_put_in_order() {
        let args = serde_json::json!({});
        let calls = [
            AssistantToolCall {
                id: "a",
                name: "f",
                arguments: &args,
            },
            AssistantToolCall {
                id: "b",
                name: "f",
                arguments: &args,
            },
        ];
        let turns = [
            ChatTurn::User("first"),
            ChatTurn::Assistant {
                text: "",
                tool_calls: &calls,
            },
            ChatTurn::Tool {
                tool_call_id: "b",
                name: None,
                content: "B",
            },
            ChatTurn::Tool {
                tool_call_id: "a",
                name: None,
                content: "A",
            },
            ChatTurn::User("last"),
        ];
        let text = render_with_images(
            PromptSource::History(&turns),
            &[1, 0, 0, 0, 2],
            true,
            &[],
            None,
        )
        .unwrap()
        .into_string();
        assert!(text.contains(&format!("<|im_start|>user\n{BLOCK}first<|im_end|>")));
        assert!(text.contains(&format!("<|im_start|>user\n{BLOCK}{BLOCK}last<|im_end|>")));
        assert_eq!(text.matches(BLOCK).count(), 3);
        // The results themselves came out as A, then B.
        assert!(text.find("\nA\n").unwrap() < text.find("\nB\n").unwrap());
    }

    /// What is counted for a tool result moves with it when the results are put in call order:
    /// the image attached to B's result stays on B's result, which is now the second one.
    #[test]
    fn a_tool_result_takes_its_images_with_it_when_the_results_are_put_in_order() {
        let args = serde_json::json!({});
        let calls = [
            AssistantToolCall {
                id: "a",
                name: "f",
                arguments: &args,
            },
            AssistantToolCall {
                id: "b",
                name: "f",
                arguments: &args,
            },
        ];
        let turns = [
            ChatTurn::User("first"),
            ChatTurn::Assistant {
                text: "",
                tool_calls: &calls,
            },
            ChatTurn::Tool {
                tool_call_id: "b",
                name: None,
                content: "B",
            },
            ChatTurn::Tool {
                tool_call_id: "a",
                name: None,
                content: "A",
            },
        ];
        let text = render_with_images(
            PromptSource::History(&turns),
            &[0, 0, 1, 0],
            true,
            &[],
            None,
        )
        .unwrap()
        .into_string();
        assert_eq!(text.matches(BLOCK).count(), 1);
        assert!(text.contains(&format!("<|im_start|>tool\n{BLOCK}B\n<|im_end|>")));
        assert!(text.contains("<|im_start|>tool\nA\n<|im_end|>"));
        assert!(text.find("\nA\n").unwrap() < text.find(BLOCK).unwrap());
    }
}
