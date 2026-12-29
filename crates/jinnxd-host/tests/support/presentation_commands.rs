#[derive(Default)]
pub struct Counts {
    pub acquired: usize,
    pub effect_captures: usize,
    pub submissions: usize,
}
impl jinnxd_vulkan::gal::PresentationCommands for Counts {
    fn acquired(&mut self, _: &mut jinnxd_vulkan::Queue) -> jinnxd_vulkan::Result<()> {
        self.acquired += 1;
        Ok(())
    }
    fn effect_capture(&mut self, _: &mut jinnxd_vulkan::Queue) -> jinnxd_vulkan::Result<()> {
        self.effect_captures += 1;
        Ok(())
    }
    fn before_submit(&mut self, _: &mut jinnxd_vulkan::Queue) -> jinnxd_vulkan::Result<()> {
        self.submissions += 1;
        Ok(())
    }
}
