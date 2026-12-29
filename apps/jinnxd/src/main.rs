#![forbid(unsafe_code)]

use std::process::ExitCode;
mod cli;
mod codec_probe;
mod config;
mod config_command;
mod frontend_services;
mod operations;
mod probe;
mod remote;
mod runtime_launch;
mod startup;
mod ui;
mod ui_preview;

#[cfg(test)]
mod startup_launch_tests;

fn main() -> ExitCode {
    // While this is the only thread, because glibc reads the limit without a lock.
    jinnxd_common::allocator::give_every_thread_an_arena();
    // Before any thread exists, so that every thread inherits the restriction.
    jinnxd_common::processor_placement::avoid_slow_island();
    // While this is the only thread, because it changes the environment.
    jinnxd_host::native_input::lift_steam_ignore_list();
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.is_empty() || args.first().is_some_and(|arg| arg == "ui") {
        return match ui::run(args.get(1..).unwrap_or_default()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("jinnxd: {error}");
                ExitCode::FAILURE
            }
        };
    }
    if args.first().is_some_and(|arg| arg == "ui-preview") {
        return match ui_preview::run(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("jinnxd: {error}");
                ExitCode::FAILURE
            }
        };
    }
    if args.len() == 1 && args[0] == "--version" {
        println!("jinnxd {} (development build)", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        println!(
            "jinnxd\n\nUsage: jinnxd [launch] [APPLICATION] [options]\n       jinnxd --list-input-ids [--config PATH]\n       jinnxd config init PATH\n       jinnxd config check PATH\n       jinnxd xci|extract|library|content|update|dlc|keys|firmware|cache|save OPERATION [arguments] [options]\n       jinnxd presentation-probe|compute-probe [options]\n       jinnxd codec-probe\n       jinnxd ui [DIRECTORY...] [options]\n       jinnxd ui-preview [DIRECTORY...] [options]\n\njinnxd APPLICATION opens the frontend and starts the game in it; jinnxd launch APPLICATION,\nand runs with --frames, --capture or --renderdoc, run it in a window of its own.\n\nLaunch options: --config PATH --set SETTING VALUE --data-directory PATH --keys PATH\n--profile NAME --update PATH --romfs PATH --arguments TEXT --width N --height N\n--fullscreen --windowed --vsync --no-vsync --docked --handheld --frames N\n--capture PATH --renderdoc TITLE --validation\n--precompile (CPU cache, exits without a window) --prewarm-shaders (Vulkan cache, exits when ready)\nCLI settings override file settings. Dotted settings use the version 2 configuration names.\n\nMaintenance operations:\nxci inspect|check-padding|trim|untrim PATH\nextract exefs|romfs|logo SOURCE DESTINATION; extract aocromfs SOURCE DESTINATION TITLE_ID\nlibrary scan DIRECTORY...; library info PATH\ncontent verify PATH checks the SHA-256 of every file in a NUP package.\nupdate list PATH; update select APPLICATION_ID PATH|none; update remove APPLICATION_ID PATH\ndlc list PATH; dlc select APPLICATION_ID SELECTION_JSON\ncontent|update|dlc autoload --application-directory PATH --search-directory PATH\nRepeat directory options to scan multiple locations.\nkeys verify|install PATH; firmware verify|install PATH; firmware current\ncache cpu|cpu-all|shader|decompressed APPLICATION_ID\nsave list|repair SPACE; save path|delete SPACE SAVE_ID\nIdentifiers use hexadecimal; save spaces use decimal.\nMaintenance accepts --config, --set, --data-directory and --keys.\n\nPresentation diagnostics also accept --overlay. F1 toggles their overlay.\nDefault game hotkeys: F1 pacing, F2 mute, F5 pause, F8 screenshot,\nF10 console mode."
        );
        println!(
            "Additional launch options:\n--update-version VERSION\n--prewarm-shaders-on DEVICE (prepare the Vulkan cache on a specific device)"
        );
        println!("Local server commands are listed by jinnxd remote --help.");
        return ExitCode::SUCCESS;
    }
    if args.first().is_some_and(|arg| arg == "codec-probe") {
        let result = if args.len() == 1 {
            codec_probe::run()
        } else {
            Err("codec-probe accepts no arguments".to_owned())
        };
        return match result {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("jinnxd: {error}");
                ExitCode::FAILURE
            }
        };
    }
    if args
        .first()
        .is_some_and(|a| a == "presentation-probe" || a == "compute-probe")
    {
        return match probe::options(&args[1..], args[0] == "compute-probe")
            .and_then(|options| jinnxd_host::run(options).map_err(|e| e.to_string()))
        {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("jinnxd: {error}");
                ExitCode::FAILURE
            }
        };
    }
    let result = if args.iter().any(|arg| arg == "--list-input-ids") {
        let settings: Vec<_> = args
            .into_iter()
            .filter(|arg| arg != "--list-input-ids")
            .collect();
        cli::list_input_ids(&settings)
    } else {
        match args.first().and_then(|arg| arg.to_str()) {
            Some("config") => config_command::run(&args[1..]),
            Some("remote") => remote::run(&args[1..]).map_err(|error| error.to_string()),
            Some("list-input-ids") => cli::list_input_ids(&args[1..]),
            Some(
                group @ ("xci" | "extract" | "library" | "content" | "update" | "dlc" | "keys"
                | "firmware" | "cache" | "save"),
            ) => operations::parse(group, &args[1..]).and_then(operations::run),
            Some("launch") => {
                cli::launch(&args[1..]).and_then(|command| runtime_launch::run(command, None))
            }
            _ => cli::launch(&args).and_then(ui::run_game),
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("jinnxd: {error}");
            ExitCode::FAILURE
        }
    }
}
