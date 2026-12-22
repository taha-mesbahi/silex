# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Rust with a self-contained HTML, CSS and JavaScript client. The chat is served from the same binary as the API.

## Purpose

Run a language model locally and see what happens while it answers. The first users are developers evaluating inference on a laptop. The primary workflow is a local chat with live performance figures. A public repository should let people reproduce measurements with their own hardware.

## Constraints

Keep prompts local. Show the real backend and precision, make cancellation easy and distinguish measured throughput from estimates. No analytics, account or remote fonts. The first release targets Apple Silicon and includes a CPU path. The working name is Silex.
