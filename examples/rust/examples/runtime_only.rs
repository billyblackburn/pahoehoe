use pahoe::{Device, Result};

fn run() -> Result<()> {
    let dev = Device::new(0)?;
    let src = vec![1.0f32, 2.5, -3.0, 4.25];
    let buf = dev.upload(&src)?;

    // Dropping Device before Buffer is safe because Buffer holds Arc<DeviceInner>.
    drop(dev);

    let dst = buf.to_vec::<f32>()?;
    assert_eq!(dst, src);
    println!("pahoe_rs_runtime_only OK");
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("FAIL: {err}");
        std::process::exit(1);
    }
}
