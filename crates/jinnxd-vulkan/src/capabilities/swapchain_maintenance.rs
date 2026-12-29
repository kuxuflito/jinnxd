//! The extension names that provide swapchain maintenance: present fences
//! and the release of acquired images that are not presented. Presentation
//! uses them when the device offers them and works without them otherwise.
//!
//! The EXT extensions were promoted to KHR extensions with the same
//! structures and command. Both forms share structure types, structure
//! layouts and the release command's signature, so ash's EXT-named structures serve
//! either form. Only the extension names and the release command's name
//! differ: a device resolves the command only under the name of the form it
//! enables.
use std::ffi::CStr;

/// The form a device enables swapchain maintenance under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SwapchainMaintenance {
    Khr,
    Ext,
}

impl SwapchainMaintenance {
    /// Every form, the preferred first. A device that offers both uses the
    /// KHR form, the one the specification maintains and the only one some
    /// drivers offer.
    pub(crate) const FORMS: [Self; 2] = [Self::Khr, Self::Ext];

    /// The device extension names of every form, in [`Self::FORMS`] order.
    pub(super) const DEVICE_EXTENSIONS: [&'static CStr; Self::FORMS.len()] = {
        let mut names = [c""; Self::FORMS.len()];
        let mut index = 0;
        while index < names.len() {
            names[index] = Self::FORMS[index].device_extension();
            index += 1;
        }
        names
    };

    /// The preferred form whose device extension `offered` reports and whose
    /// surface extension the instance enabled, as `instance_forms` lists.
    pub(super) fn choose(offered: impl Fn(&CStr) -> bool, instance_forms: &[Self]) -> Option<Self> {
        Self::FORMS
            .into_iter()
            .find(|form| offered(form.device_extension()) && instance_forms.contains(form))
    }

    pub(crate) const fn device_extension(self) -> &'static CStr {
        match self {
            Self::Khr => c"VK_KHR_swapchain_maintenance1",
            Self::Ext => c"VK_EXT_swapchain_maintenance1",
        }
    }

    /// The instance extension the device extension depends on.
    pub(crate) const fn surface_extension(self) -> &'static CStr {
        match self {
            Self::Khr => c"VK_KHR_surface_maintenance1",
            Self::Ext => c"VK_EXT_surface_maintenance1",
        }
    }

    /// `vkReleaseSwapchainImages` under this form's name.
    pub(crate) const fn release_command(self) -> &'static CStr {
        match self {
            Self::Khr => c"vkReleaseSwapchainImagesKHR",
            Self::Ext => c"vkReleaseSwapchainImagesEXT",
        }
    }
}
