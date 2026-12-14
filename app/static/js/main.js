/**
 * Marks the nav link matching the current path.
 */
(function () {
    var path = window.location.pathname;
    document.querySelectorAll(".site-nav a").forEach(function (link) {
        var href = link.getAttribute("href");
        if (href === path || (href !== "/" && path.startsWith(href))) {
            link.classList.add("is-active");
            link.setAttribute("aria-current", "page");
        }
    });
})();
