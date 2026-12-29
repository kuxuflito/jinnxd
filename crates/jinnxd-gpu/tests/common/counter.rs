#[derive(Default)]
pub struct View(pub jinnxd_vulkan::graphics::CounterRead);
impl jinnxd_vulkan::gal::CounterView for View {
    fn counter_read(&self) -> &jinnxd_vulkan::graphics::CounterRead {
        &self.0
    }
}
