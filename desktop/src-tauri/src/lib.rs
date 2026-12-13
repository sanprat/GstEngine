use std::sync::Mutex;
use tauri::{Manager, RunEvent};
use tauri_plugin_shell::process::CommandChild;
use tauri_plugin_shell::ShellExt;

struct SidecarState(Mutex<Option<CommandChild>>);

fn kill_sidecar(child: CommandChild) {
    let pid = child.pid();
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        let _ = std::process::Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .creation_flags(CREATE_NO_WINDOW)
            .output();
    }
    let _ = child.kill();
}

fn spawn_sidecar(app: &tauri::AppHandle) -> Result<(), String> {
    let state = app.state::<SidecarState>();
    let mut guard = state.0.lock().unwrap();
    if let Some(old) = guard.take() {
        kill_sidecar(old);
    }
    let sidecar = app.shell().sidecar("gst-backend").map_err(|e| e.to_string())?;
    let (_rx, child) = sidecar.spawn().map_err(|e| e.to_string())?;
    *guard = Some(child);
    Ok(())
}

#[tauri::command]
fn start_backend(app: tauri::AppHandle) -> Result<(), String> {
    std::thread::spawn(move || {
        let _ = spawn_sidecar(&app);
    });
    Ok(())
}

#[tauri::command]
fn stop_backend(app: tauri::AppHandle) {
    let state = app.state::<SidecarState>();
    let child = state.0.lock().unwrap().take();
    if let Some(child) = child {
        kill_sidecar(child);
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .manage(SidecarState(Mutex::new(None)))
        .invoke_handler(tauri::generate_handler![start_backend, stop_backend])
        .setup(|app| {
            let handle = app.handle().clone();
            std::thread::spawn(move || {
                let _ = spawn_sidecar(&handle);
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building GstEngine Desktop");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            let state = app_handle.state::<SidecarState>();
            let child = state.0.lock().unwrap().take();
            if let Some(child) = child {
                kill_sidecar(child);
            }
        }
    });
}
