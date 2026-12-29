use jinnxd_filesystem::ContentPaths;
mod support;
use support::Temp;
#[test]
fn aliases_and_switch_conversion_preserve_content_roots() {
    let t = Temp::new();
    let paths = ContentPaths::new(&t.0).unwrap();
    assert_eq!(
        paths
            .to_host("@SystemContent:/registered/a.nca")
            .unwrap()
            .unwrap(),
        t.0.join("bis/system/Contents/registered/a.nca")
    );
    assert_eq!(
        paths
            .to_host("@SdCardContent:/registered/a.nca")
            .unwrap()
            .unwrap(),
        t.0.join("sdcard/Nintendo/Contents/registered/a.nca")
    );
    assert_eq!(
        paths.to_host("bis:/user/save").unwrap().unwrap(),
        t.0.join("bis/user/save")
    );
    assert!(paths.to_host("@System:no-leading-slash").unwrap().is_none());
    assert!(paths.to_host("@System:/../../../escape").unwrap().is_none());
}
